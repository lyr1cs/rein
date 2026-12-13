//! REST API layer for the rein web GUI.
//! Routes `/api/*` requests to store/ops functions, returning JSON.
//! Also serves the embedded SPA when the `gui` feature is enabled.

use bytes::Bytes;
use http_body_util::combinators::BoxBody;
use http_body_util::{BodyExt, Full};
use hyper::{Method, Request, Response, StatusCode};
use serde_json::json;

use crate::config::ReinConfig;

pub type BoxedResponse = Response<BoxBody<Bytes, std::convert::Infallible>>;
const HTTP_SESSION_COOKIE: &str = "rein_http_token";

/// Default cap on REST request body size. Overridable via
/// `REIN_REST_MAX_BODY_BYTES`. 1 MiB is generous for JSON params on any
/// current op; ingest_session enforces its own 500 KB ceiling after decode.
const DEFAULT_MAX_BODY_BYTES: usize = 1024 * 1024;

/// Read the full body into a `Bytes` buffer, rejecting anything beyond the
/// configured cap. Cap is enforced **progressively** — chunks are checked
/// as they arrive so a chunked body that reports `upper = None` (no
/// advertised upper bound) cannot buffer gigabytes before the cap fires.
/// The `size_hint().upper()` pre-check still runs for well-behaved bodies
/// so we short-circuit before reading anything when possible.
///
/// Returns `Err(413-response)` when the cap is exceeded,
/// `Err(400-response)` on transport errors reading the body, and
/// `Err(408-response)` when the body has not arrived as a whole within
/// [`BODY_READ_TIMEOUT`].
// clippy 1.98 (`result_large_err`): the Err side is a hyper::Response used
// directly as the HTTP reply; boxing it buys nothing on this cold path.
#[allow(clippy::result_large_err)]
pub async fn collect_body_capped<B>(body: B) -> Result<Bytes, BoxedResponse>
where
    B: hyper::body::Body<Data = Bytes> + Unpin,
    B::Error: std::fmt::Display,
{
    collect_body_capped_within(body, BODY_READ_TIMEOUT).await
}

/// How long a request's body may take to arrive, as a whole.
pub const BODY_READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

/// [`collect_body_capped`] with the time the body may take: a body that
/// has not arrived as a whole `within` that time is answered 408, so a
/// client that sends its headers and then trickles or stalls the body does
/// not hold the request open.
#[allow(clippy::result_large_err)]
pub async fn collect_body_capped_within<B>(
    body: B,
    within: std::time::Duration,
) -> Result<Bytes, BoxedResponse>
where
    B: hyper::body::Body<Data = Bytes> + Unpin,
    B::Error: std::fmt::Display,
{
    match tokio::time::timeout(within, collect_body_capped_unhurried(body)).await {
        Ok(collected) => collected,
        Err(_) => Err(error_response(
            StatusCode::REQUEST_TIMEOUT,
            "the request body did not arrive in time",
        )),
    }
}

#[allow(clippy::result_large_err)]
async fn collect_body_capped_unhurried<B>(body: B) -> Result<Bytes, BoxedResponse>
where
    B: hyper::body::Body<Data = Bytes> + Unpin,
    B::Error: std::fmt::Display,
{
    let max = std::env::var("REIN_REST_MAX_BODY_BYTES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DEFAULT_MAX_BODY_BYTES);

    // Size-hint pre-check: if the body advertises an upper bound above the
    // cap, reject immediately instead of streaming until we blow the limit.
    // Not authoritative (size_hint is advisory) — the progressive check
    // below is the real guard.
    let hint = body.size_hint();
    if let Some(upper) = hint.upper() {
        if upper as usize > max {
            return Err(error_response(
                StatusCode::PAYLOAD_TOO_LARGE,
                &format!("request body exceeds {max} byte cap"),
            ));
        }
    }

    let mut body = body;
    let mut buf = bytes::BytesMut::with_capacity(initial_body_capacity(hint.lower(), max));
    loop {
        let next = std::future::poll_fn(|cx| std::pin::Pin::new(&mut body).poll_frame(cx)).await;
        let frame = match next {
            Some(Ok(frame)) => frame,
            Some(Err(e)) => {
                return Err(error_response(
                    StatusCode::BAD_REQUEST,
                    &format!("body read error: {e}"),
                ));
            }
            None => break,
        };
        // Only data frames contribute to the body size cap. Trailer frames
        // (if any) are ignored for cap accounting but still consumed.
        if let Ok(data) = frame.into_data() {
            if buf.len().saturating_add(data.len()) > max {
                return Err(error_response(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    &format!("request body exceeds {max} byte cap"),
                ));
            }
            buf.extend_from_slice(&data);
        }
    }
    Ok(buf.freeze())
}

/// How much to reserve for a body before any of it has arrived. The
/// advertised length is only a claim, so at most
/// [`INITIAL_BODY_CAPACITY_LIMIT`] is reserved up front; the buffer grows
/// as data actually arrives.
const INITIAL_BODY_CAPACITY_LIMIT: usize = 64 * 1024;

fn initial_body_capacity(advertised_lower: u64, max: usize) -> usize {
    advertised_lower.min(INITIAL_BODY_CAPACITY_LIMIT.min(max) as u64) as usize
}

/// The device a push request was authenticated as: put into the request's
/// extensions by the HTTP server for `POST /api/sync/push`
/// (`mcp/device_push.rs`), and required by that route's handler. Nothing
/// in a request's headers or body can set it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PushDevice(pub String);

fn json_response(status: StatusCode, body: serde_json::Value) -> BoxedResponse {
    let json_bytes = serde_json::to_vec(&body).unwrap_or_default();
    // AGPL §13: every network response carries a pointer to the source.
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .header("x-source-code", crate::SOURCE_URL)
        .header("x-license", crate::LICENSE_SPDX)
        .body(
            Full::new(Bytes::from(json_bytes))
                .map_err(|never: std::convert::Infallible| match never {})
                .boxed(),
        )
        .unwrap_or_else(|_| {
            Response::new(
                Full::new(Bytes::from(r#"{"error":"internal"}"#))
                    .map_err(|never: std::convert::Infallible| match never {})
                    .boxed(),
            )
        })
}

/// Like `json_response` but forbids any cache from keeping the body (secrets).
fn json_response_no_store(status: StatusCode, body: serde_json::Value) -> BoxedResponse {
    let mut resp = json_response(status, body);
    resp.headers_mut().insert(
        hyper::header::CACHE_CONTROL,
        hyper::header::HeaderValue::from_static("no-store"),
    );
    resp.headers_mut().insert(
        hyper::header::PRAGMA,
        hyper::header::HeaderValue::from_static("no-cache"),
    );
    resp
}

fn error_response(status: StatusCode, msg: &str) -> BoxedResponse {
    json_response(status, json!({ "error": msg }))
}

const INTERNAL_ERROR_MESSAGE: &str = "internal server error";

/// 500 answer for a failure inside the server (store open, SQLite, search).
/// The error text can name filesystem paths, tables, SQL and stored
/// values, so the caller gets a fixed message, the WARN line names the
/// handler and step (`context`) only, and the text is logged at DEBUG.
/// Nothing from the request is logged.
fn internal_error_response(context: &str, err: &dyn std::fmt::Display) -> BoxedResponse {
    tracing::debug!(error = %err, context, "REST request failed inside the server");
    tracing::warn!(context, "REST request failed inside the server");
    error_response(StatusCode::INTERNAL_SERVER_ERROR, INTERNAL_ERROR_MESSAGE)
}

/// Answer for an error that carries its own status: 4xx text is feedback for
/// the caller and is returned as is, 5xx text is replaced by the generic
/// message and logged at DEBUG, with a WARN line that names the handler
/// and the status only.
fn kinded_error_response(
    context: &str,
    status: StatusCode,
    err: &dyn std::fmt::Display,
) -> BoxedResponse {
    if status.is_server_error() {
        tracing::debug!(error = %err, context, "REST request failed inside the server");
        tracing::warn!(
            context,
            status = status.as_u16(),
            "REST request failed inside the server"
        );
        error_response(status, INTERNAL_ERROR_MESSAGE)
    } else {
        error_response(status, &err.to_string())
    }
}

fn secure_cookie_suffix(secure: bool) -> &'static str {
    if secure {
        "; Secure"
    } else {
        ""
    }
}

/// Session cookie scoped to `Path=/api` (deliberately NOT broadened to `/`).
/// The v1.0 `/v1/*` versioned surface is authenticated with a header token
/// (`Authorization: Bearer <REIN_HTTP_TOKEN>` or `x-rein-token`), which is
/// path-independent — so `/v1` clients need no cookie. Keeping this long-lived
/// static credential on `/api` avoids sending it to `/oauth/authorize` (where
/// it would otherwise satisfy `owner_authorized` and bypass the short-lived
/// `rein_oauth_owner` approval window) and to `/mcp`. HttpOnly + SameSite=Strict.
fn session_cookie_value(token: &str, secure: bool) -> String {
    let secure = secure_cookie_suffix(secure);
    format!("{HTTP_SESSION_COOKIE}={token}; HttpOnly; SameSite=Strict; Path=/api{secure}")
}

fn clear_session_cookie_value(secure: bool) -> String {
    let secure = secure_cookie_suffix(secure);
    format!("{HTTP_SESSION_COOKIE}=; HttpOnly; SameSite=Strict; Path=/api; Max-Age=0{secure}")
}

fn clear_legacy_session_cookie_value() -> String {
    format!("{HTTP_SESSION_COOKIE}=; HttpOnly; SameSite=Lax; Path=/api/; Max-Age=0")
}

fn clear_legacy_root_session_cookie_value() -> String {
    format!("{HTTP_SESSION_COOKIE}=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0")
}

fn session_cookies_should_be_secure(config: &ReinConfig) -> bool {
    config
        .server
        .public_url
        .as_deref()
        .map(str::trim)
        .and_then(|url| url.get(..8))
        .is_some_and(|scheme| scheme.eq_ignore_ascii_case("https://"))
}

fn oauth_owner_cookie_value(token: &str, secure: bool) -> String {
    let secure = secure_cookie_suffix(secure);
    format!(
        "{}={token}; HttpOnly; SameSite=Lax; Path=/oauth/authorize; Max-Age=600{secure}",
        crate::auth::oauth::OAUTH_OWNER_COOKIE
    )
}

fn clear_oauth_owner_cookie_value(secure: bool) -> String {
    let secure = secure_cookie_suffix(secure);
    format!(
        "{}=; HttpOnly; SameSite=Lax; Path=/oauth/authorize; Max-Age=0{secure}",
        crate::auth::oauth::OAUTH_OWNER_COOKIE
    )
}

fn json_response_with_cookies(
    status: StatusCode,
    body: serde_json::Value,
    cookies: &[String],
) -> BoxedResponse {
    let json_bytes = serde_json::to_vec(&body).unwrap_or_default();
    // AGPL §13: every network response carries a pointer to the source.
    let mut builder = Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .header("x-source-code", crate::SOURCE_URL)
        .header("x-license", crate::LICENSE_SPDX);
    for cookie in cookies {
        builder = builder.header(hyper::header::SET_COOKIE, cookie.as_str());
    }
    builder
        .body(
            Full::new(Bytes::from(json_bytes))
                .map_err(|never: std::convert::Infallible| match never {})
                .boxed(),
        )
        .unwrap_or_else(|_| {
            Response::new(
                Full::new(Bytes::from(r#"{"error":"internal"}"#))
                    .map_err(|never: std::convert::Infallible| match never {})
                    .boxed(),
            )
        })
}

fn parse_bounded_usize(
    query: &std::collections::HashMap<String, String>,
    key: &str,
    default: usize,
    min: usize,
    max: usize,
) -> Result<usize, String> {
    match query.get(key) {
        Some(raw) => {
            let value = raw
                .parse::<usize>()
                .map_err(|_| format!("invalid '{key}' parameter"))?;
            Ok(value.clamp(min, max))
        }
        None => Ok(default.clamp(min, max)),
    }
}

fn parse_bounded_i64(
    query: &std::collections::HashMap<String, String>,
    key: &str,
    default: i64,
    min: i64,
    max: i64,
) -> Result<i64, String> {
    match query.get(key) {
        Some(raw) => {
            let value = raw
                .parse::<i64>()
                .map_err(|_| format!("invalid '{key}' parameter"))?;
            Ok(value.clamp(min, max))
        }
        None => Ok(default.clamp(min, max)),
    }
}

/// Parse query string into key-value pairs with percent-decoding.
fn parse_query(uri: &hyper::Uri) -> std::collections::HashMap<String, String> {
    uri.query()
        .map(|q| {
            q.split('&')
                .filter_map(|pair| {
                    let mut parts = pair.splitn(2, '=');
                    let key = parts.next()?;
                    let value = parts.next().unwrap_or("");
                    // Skip pairs with invalid UTF-8 in key or value.
                    Some((
                        percent_decode_component(key, true)?,
                        percent_decode_component(value, true)?,
                    ))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Percent-decode a URI component. Query-string components treat `+` as a
/// space; path segments must preserve literal `+`.
fn percent_decode_component(s: &str, plus_as_space: bool) -> Option<String> {
    let s = if plus_as_space {
        s.replace('+', " ")
    } else {
        s.to_string()
    };
    let mut out = Vec::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(byte) =
                u8::from_str_radix(std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or(""), 16)
            {
                out.push(byte);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).ok()
}

/// Percent-decode with lossy fallback for legacy route handlers that extract
/// IDs from path strings directly. Returns the raw string on UTF-8 failure so
/// downstream handlers can handle the invalid ID (typically a 404 from the DB
/// query). Use `percent_decode` (returns `Option`) for template matching.
fn percent_decode_lossy(s: &str) -> String {
    percent_decode_component(s, false).unwrap_or_else(|| s.to_string())
}

/// Try to handle an API or GUI request. Returns `Some(response)` if matched, `None` to fall through to MCP.
///
/// This body-less variant is the backwards-compatible entry point used by
/// tests that build requests with `.body(())`. Production callers should use
/// [`handle_rest_request_with_body`] which threads the collected body bytes
/// through to JSON-body ops (H5). A None body at an inventory POST/PUT/PATCH/
/// DELETE with a params struct yields a 400 from the macro-emitted prep block.
pub async fn handle_rest_request<B>(
    req: &Request<B>,
    config: &ReinConfig,
) -> Option<BoxedResponse> {
    handle_rest_request_with_body(req, None, config).await
}

/// Resolve the inventory `OpsRestEntry` for a given method + path without
/// building path values. Tries exact match first, then template match.
///
/// Used in two phases: (1) pre-body auth gate in `handle_api_request`, and
/// (2) inside `try_dispatch_inventory_rest` where path values are extracted.
/// Doing both with the same resolver guarantees they agree on which entry wins.
pub(crate) fn resolve_route(
    method: &Method,
    path: &str,
) -> Option<&'static crate::ops::OpsRestEntry> {
    // First: O(n) exact match on path_template string — cheapest case.
    if let Some(entry) = inventory::iter::<crate::ops::OpsRestEntry>()
        .find(|e| e.method == *method && e.path_template == path)
    {
        return Some(entry);
    }
    // Second: template match — only entries with non-empty path_segments.
    let req_segs = split_path_segments(path);
    inventory::iter::<crate::ops::OpsRestEntry>()
        .filter(|e| e.method == *method && !e.path_segments.is_empty())
        .find(|e| match_path_template(e.path_segments, &req_segs).is_some())
}

/// Production entry point for `/api/*` requests. Consumes the `Request<B>`
/// by value so body bytes can be collected for POST/PUT/PATCH/DELETE ops,
/// then rebuilds a body-less probe (`Request<()>`) that downstream REST
/// handlers use for header and URI access.
///
/// Always returns a response — `/api/*` paths either match a route or
/// receive a 404. Callers do not need to handle fall-through for this
/// entry point.
///
/// **Auth ordering invariant**: for inventory routes, the declared
/// `AuthPolicy` is enforced *before* body collection. An unauthenticated
/// POST must hit 403 without paying the 1 MiB body read — otherwise an
/// anonymous client can force the server to drain a large body and use
/// the 403/413 status difference to probe the body cap. The resolve_route
/// helper runs both exact and template match so templated routes are
/// protected at the same point as literal routes.
pub async fn handle_api_request<B>(req: Request<B>, config: &ReinConfig) -> BoxedResponse
where
    B: hyper::body::Body<Data = Bytes> + Unpin,
    B::Error: std::fmt::Display,
{
    // Pre-body auth gate: resolve the inventory entry (exact or template) and
    // enforce its declared AuthPolicy before any body bytes are consumed.
    // Routes not in inventory (legacy match arms in handle_api) do their own
    // auth checks inline, so no ordering inversion there.
    if let Some(entry) = resolve_route(req.method(), req.uri().path()) {
        if !matches!(entry.auth_policy, crate::ops::AuthPolicy::Public) {
            if let Err(resp) = enforce_auth_policy(&req, entry.auth_policy, config) {
                return resp;
            }
        }
    }

    // The device push decides who is asking, and wants the mutation marker,
    // before a byte of the body is read, like the inventory routes above.
    if crate::auth::policy::is_device_push(req.method(), req.uri().path()) {
        if let Err(resp) = require_push_device(&req) {
            return resp;
        }
    }

    // Clearing the session is open to every caller under every policy
    // and uses no body: the marker is asked for first and no body is
    // waited for, so that a caller without a credential cannot hold a
    // connection for as long as a body may take.
    let clears_session = req.method() == Method::DELETE && req.uri().path() == "/api/session";
    if clears_session {
        if let Err(resp) = require_mutation_marker(&req) {
            return resp;
        }
    }

    let is_body_method = !clears_session
        && matches!(
            *req.method(),
            Method::POST | Method::PUT | Method::PATCH | Method::DELETE,
        );
    let (parts, body) = req.into_parts();
    let body_bytes = if is_body_method {
        match collect_body_capped(body).await {
            Ok(bytes) => Some(bytes),
            Err(resp) => return resp,
        }
    } else {
        None
    };
    let probe: Request<()> = Request::from_parts(parts, ());
    handle_rest_request_with_body(&probe, body_bytes, config)
        .await
        .unwrap_or_else(|| error_response(StatusCode::NOT_FOUND, "unknown API endpoint"))
}

/// Body-aware variant. Production service_fn collects the request body into
/// `Bytes` (with a max-size cap) and passes `Some(bytes)` here so POST/PUT/
/// PATCH/DELETE inventory ops can decode their JSON body. Tests that need to
/// exercise the body-JSON path construct Bytes directly and call this.
pub async fn handle_rest_request_with_body<B>(
    req: &Request<B>,
    body: Option<Bytes>,
    config: &ReinConfig,
) -> Option<BoxedResponse> {
    crate::ops::inventory::ensure_unique_registrations();
    let path = req.uri().path();
    let method = req.method();

    // Only intercept /api/* and GUI asset paths
    if path.starts_with("/api/") {
        Some(handle_api(req, method, path, req.uri(), body, config).await)
    } else if config.server.gui_enabled && !path.starts_with("/mcp") {
        Some(serve_gui(path))
    } else {
        None
    }
}

/// Dispatch the declared `AuthPolicy` to the existing per-kind gate helpers.
/// Returns `Err(response)` when the request fails the gate; the caller
/// (inventory REST dispatcher) short-circuits with that response.
#[allow(clippy::result_large_err)]
fn enforce_auth_policy<B>(
    req: &Request<B>,
    policy: crate::ops::AuthPolicy,
    config: &ReinConfig,
) -> Result<(), BoxedResponse> {
    match policy {
        crate::ops::AuthPolicy::Public => Ok(()),
        crate::ops::AuthPolicy::MutationMarker => require_mutation_marker(req),
        crate::ops::AuthPolicy::ReadToken => require_read_token(req, config),
    }
}

fn constant_time_eq(left: &str, right: &str) -> bool {
    use sha2::{Digest, Sha256};

    let left_hash = Sha256::digest(left.as_bytes());
    let right_hash = Sha256::digest(right.as_bytes());
    left_hash
        .iter()
        .zip(right_hash.iter())
        .fold(0u8, |acc, (x, y)| acc | (x ^ y))
        == 0
}

fn cookie_values(headers: &hyper::HeaderMap, name: &str) -> Vec<String> {
    let mut values = Vec::new();
    for header in headers.get_all(hyper::header::COOKIE) {
        let Ok(cookies) = header.to_str() else {
            continue;
        };
        for part in cookies.split(';') {
            let Some((key, value)) = part.trim().split_once('=') else {
                continue;
            };
            if key.trim() == name {
                values.push(value.trim().to_string());
            }
        }
    }
    values
}

#[allow(clippy::result_large_err)] // BoxedResponse is already a boxed body; boxing again would force every caller to dereference.
fn require_mutation_marker<B>(req: &Request<B>) -> Result<(), BoxedResponse> {
    let marker = req
        .headers()
        .get("x-rein-action")
        .and_then(|value| value.to_str().ok())
        .unwrap_or("");
    if marker == "1" {
        Ok(())
    } else {
        Err(error_response(
            StatusCode::FORBIDDEN,
            "mutation requests require x-rein-action: 1",
        ))
    }
}

/// Require an `x-rein-token` header matching `$REIN_HTTP_TOKEN` for sensitive reads.
///
/// Used for endpoints that return raw upstream transcripts (e.g. `/api/artifacts`).
/// Explicit `auth = "public"` and `auth = "loopback_only"` make the static token
/// irrelevant for these read gates; owner/admin gates still require the owner
/// token. Otherwise, when `REIN_HTTP_TOKEN` is unset, the gate is permissive to
/// preserve localhost-only dev convenience. When it IS set, the token must match.
#[allow(clippy::result_large_err)] // BoxedResponse is already a boxed body.
fn require_read_token<B>(req: &Request<B>, config: &ReinConfig) -> Result<(), BoxedResponse> {
    if matches!(
        config.server.auth,
        Some(
            crate::config::AuthPolicyConfig::Public | crate::config::AuthPolicyConfig::LoopbackOnly
        )
    ) {
        return Ok(());
    }
    if matches!(
        config.server.auth,
        Some(crate::config::AuthPolicyConfig::OAuth)
    ) && crate::auth::oauth::verify_bearer(config, req.headers())
    {
        return Ok(());
    }
    let Some(expected) = config.http_token() else {
        return Ok(());
    };
    if request_has_static_read_token(req.headers(), expected.trim()) {
        Ok(())
    } else {
        Err(error_response(
            StatusCode::UNAUTHORIZED,
            "missing or invalid protected-read credential",
        ))
    }
}

#[allow(clippy::result_large_err)] // BoxedResponse is already a boxed body.
fn require_owner_token<B>(config: &ReinConfig, req: &Request<B>) -> Result<(), BoxedResponse> {
    let Some(expected) = config.http_token() else {
        return Err(error_response(
            StatusCode::UNAUTHORIZED,
            "REIN_HTTP_TOKEN is not configured for owner-only endpoint",
        ));
    };
    if request_has_static_read_token(req.headers(), expected.trim()) {
        Ok(())
    } else {
        Err(error_response(
            StatusCode::UNAUTHORIZED,
            "missing or invalid owner credential",
        ))
    }
}

fn request_has_static_read_token(headers: &hyper::HeaderMap, expected: &str) -> bool {
    let presented = headers
        .get("x-rein-token")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let auth_header = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let expected_bearer = format!("Bearer {expected}");
    let session_cookie_matches = cookie_values(headers, HTTP_SESSION_COOKIE)
        .iter()
        .any(|value| constant_time_eq(value, expected));
    constant_time_eq(presented, expected)
        || constant_time_eq(auth_header, &expected_bearer)
        || session_cookie_matches
}

async fn handle_api<B>(
    req: &Request<B>,
    method: &Method,
    path: &str,
    uri: &hyper::Uri,
    body: Option<Bytes>,
    config: &ReinConfig,
) -> BoxedResponse {
    let query = parse_query(uri);

    // Pre-inventory guard: GET /api/doctor with fix=true is disallowed — fixes
    // require POST with the mutation marker. Without this check the inventory
    // doctor op would happily run with fix=true on a read-method request.
    if method == Method::GET
        && path == "/api/doctor"
        && query
            .get("fix")
            .map(|v| matches!(v.as_str(), "1" | "true" | "yes"))
            .unwrap_or(false)
    {
        return error_response(
            StatusCode::METHOD_NOT_ALLOWED,
            "doctor fixes require POST /api/doctor?fix=true",
        );
    }

    // A1: migrated ops get first crack via OpsRestEntry inventory. Falls through
    // to the legacy match for routes that aren't yet migrated. The `req` ref is
    // threaded in so the H3 auth gate can inspect headers before dispatch.
    // H5 (Phase 2.2): body bytes are threaded in for POST/PUT/PATCH/DELETE ops
    // that declare a params struct; GET ops still read from query string.
    // Literal routes below may still need the body after the inventory
    // dispatcher consumed it (`Bytes` clones are refcounted).
    let literal_body = body.clone();
    if let Some(resp) = try_dispatch_inventory_rest(req, method, path, uri, body, config).await {
        return resp;
    }

    match (method, path) {
        // --- Read endpoints ---
        (&Method::GET, "/api/activity") => api_activity(config, &query),
        // GET /api/dedup_decisions migrated to #[op] inventory (dedup_log op in
        // ops/handlers/maintenance.rs); served via try_dispatch_inventory_rest above.
        (&Method::GET, "/api/intelligent_merge_metrics") => api_intelligent_merge_metrics(),
        // v0.27.1 E direction (spec §7 Layer 2): drift κ + Layer 1 J3 κ +
        // alert counts. Pure read; no auth. Cold-start (no AdaptiveState
        // row, no judge_calibration_state field) returns the zero-value
        // shape so the GUI never sees `undefined`.
        (&Method::GET, "/api/judge/calibration") => api_judge_calibration(config),
        (&Method::GET, "/api/version") => json_response(
            StatusCode::OK,
            json!({ "version": env!("CARGO_PKG_VERSION") }),
        ),
        (&Method::GET, "/api/oauth/clients") => match require_owner_token(config, req) {
            Ok(()) => api_oauth_clients(config),
            Err(response) => response,
        },
        (&Method::POST, p) if oauth_client_to_revoke(p).is_some() => {
            match require_mutation_marker(req) {
                Ok(()) => match require_owner_token(config, req) {
                    Ok(()) => {
                        let rest = oauth_client_to_revoke(p).unwrap_or_default();
                        let client_id = percent_decode_lossy(rest.trim_end_matches('/'));
                        api_oauth_revoke_client(config, &client_id)
                    }
                    Err(response) => response,
                },
                Err(response) => response,
            }
        }
        // Both GET and POST /api/doctor are served via OpsRestEntry
        // inventory (see ops/handlers/diagnostics.rs). POST migrated in
        // Phase 2.2 as the first `auth = "mutation_marker"` real consumer;
        // H5 JSON body carries the `network` flag. GUI/curl clients must
        // send body instead of `?fix=true` query string.
        (&Method::POST, "/api/providers/reveal") => match require_mutation_marker(req) {
            Ok(()) => match require_owner_token(config, req) {
                Ok(()) => api_providers_reveal(config, literal_body.as_deref()),
                Err(response) => response,
            },
            Err(response) => response,
        },
        (&Method::POST, "/api/session") => match require_mutation_marker(req) {
            Ok(()) => match require_owner_token(config, req) {
                Ok(()) => api_create_session(config),
                Err(response) => response,
            },
            Err(response) => response,
        },
        (&Method::POST, "/api/sync/push") => api_sync_push(req, literal_body.as_deref(), config),
        (&Method::DELETE, "/api/session") => match require_mutation_marker(req) {
            Ok(()) => api_clear_session(config),
            Err(response) => response,
        },
        (&Method::GET, "/api/recall_stream") => api_recall_stream(config, &query),
        (&Method::GET, p)
            if p.starts_with("/api/memories") && !p.contains('/') || p == "/api/memories" =>
        {
            match require_read_token(req, config) {
                Ok(()) => api_recall(config, &query),
                Err(response) => response,
            }
        }
        // GET /api/memoirs migrated to #[op] inventory (see ops/handlers/knowledge.rs).
        // The inventory dispatcher at try_dispatch_inventory_rest intercepts this path
        // before the match arm below, leaving only the sub-path handler in place.
        (&Method::GET, p) if p.starts_with("/api/memoirs/") => {
            handle_memoir_path(config, p, &query)
        }
        (&Method::GET, "/api/timeline") => api_timeline(config, &query),
        (&Method::GET, "/api/episodes") => api_episodes(config, &query),
        (&Method::GET, "/api/artifacts") => match require_read_token(req, config) {
            Ok(()) => api_artifacts(config, &query),
            Err(response) => response,
        },
        (&Method::GET, p) if p.starts_with("/api/artifacts/") => {
            match require_read_token(req, config) {
                Ok(()) => {
                    let id = percent_decode_lossy(&p["/api/artifacts/".len()..]);
                    api_artifact_detail(config, &id, &query)
                }
                Err(response) => response,
            }
        }

        _ => error_response(StatusCode::NOT_FOUND, "unknown API endpoint"),
    }
}

/// What a device push needs before its body is looked at: the device the
/// server authenticated the request as ([`PushDevice`]), else 401 with a
/// body that says nothing more, the same for a missing, malformed, unknown
/// or revoked token and for a caller the auth policy let through on
/// another credential; then the mutation marker, else 403.
#[allow(clippy::result_large_err)] // BoxedResponse is already a boxed body.
fn require_push_device<B>(req: &Request<B>) -> Result<String, BoxedResponse> {
    let Some(PushDevice(device_id)) = req.extensions().get::<PushDevice>() else {
        return Err(push_unauthorized());
    };
    require_mutation_marker(req)?;
    Ok(device_id.clone())
}

/// The one 401 of the device push: no active device of this hub is
/// behind the request. The same body whatever the reason.
pub(crate) fn push_unauthorized() -> BoxedResponse {
    json_response_no_store(StatusCode::UNAUTHORIZED, json!({ "error": "unauthorized" }))
}

/// The client id part of `/api/oauth/clients/<id>/revoke`, as it stands in
/// the path; `None` for any other path. `/api/oauth/clients/revoke` is
/// another path: its prefix and its suffix share the slash, and it names
/// no client.
fn oauth_client_to_revoke(path: &str) -> Option<&str> {
    path.strip_prefix("/api/oauth/clients/")?
        .strip_suffix("/revoke")
}

/// The one 503 of the device push: this server cannot receive it now. The
/// same answer for a database that is not a hub, one that lacks a hub
/// table, a device that has a push in flight, a hub that is applying as
/// many pushes as it takes at a time, and (from the server, before
/// dispatch) a token that could not be looked up. A device reports it as
/// `unreachable`, stops that push, and sends what is pending with its
/// next one.
pub(crate) fn push_unavailable() -> BoxedResponse {
    json_response_no_store(
        StatusCode::SERVICE_UNAVAILABLE,
        json!({ "error": "this server cannot receive a push now" }),
    )
}

/// How many pushes one database has applied at a time, over all devices:
/// as many as the machine has cores (its available parallelism), since a
/// push is applied on the thread that serves it and keeps a core busy for
/// as long as its items take; and two at least, so that on a machine with
/// one core two devices that push at the same moment are both served.
pub(crate) fn most_pushes_in_flight() -> usize {
    most_pushes_for(
        std::thread::available_parallelism()
            .ok()
            .map(std::num::NonZeroUsize::get),
    )
}

/// [`most_pushes_in_flight`] for a machine with this available
/// parallelism (`None` when the system does not say).
fn most_pushes_for(parallelism: Option<usize>) -> usize {
    parallelism.unwrap_or(1).max(2)
}

/// The pushes being applied now, as `(database, device)`.
static PUSHES_IN_FLIGHT: std::sync::Mutex<
    std::collections::BTreeSet<(std::path::PathBuf, String)>,
> = std::sync::Mutex::new(std::collections::BTreeSet::new());

/// The right to apply one push: held while its items are applied, given
/// back when it is dropped.
pub(crate) struct PushSlot(Option<(std::path::PathBuf, String)>);

impl Drop for PushSlot {
    fn drop(&mut self) {
        if let Some(key) = self.0.take() {
            PUSHES_IN_FLIGHT
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .remove(&key);
        }
    }
}

/// Takes the slot for a push of `device_id` on the database at `path`.
/// `None` while that device has a push in flight there, and while `most`
/// pushes are in flight on that database: the request is then answered
/// 503 without being applied, which a device takes as "try later". A
/// device pushes one request at a time, so its own pushes meet the first
/// rule only while a request it timed out on is still being applied.
pub(crate) fn take_push_slot(
    path: &std::path::Path,
    device_id: &str,
    most: usize,
) -> Option<PushSlot> {
    let mut in_flight = PUSHES_IN_FLIGHT
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let key = (path.to_path_buf(), device_id.to_string());
    if in_flight.contains(&key) || in_flight.iter().filter(|(db, _)| db == path).count() >= most {
        return None;
    }
    in_flight.insert(key.clone());
    Some(PushSlot(Some(key)))
}

/// `POST /api/sync/push`: a device of this hub uploads (`hub/server/`).
///
/// In this order:
/// 1. no authenticated device → 401, the mutation marker missing → 403
///    ([`require_push_device`]; `handle_api_request` has run it before
///    reading the body, where a body over the cap is a 413);
/// 2. a body that is not a push request → 400;
/// 3. the device has a push in flight already, or as many pushes are in
///    flight on this database as it takes at a time
///    ([`take_push_slot`]) → 503, nothing applied;
/// 4. a database that is not a hub, or lacks a hub server table → 503;
/// 5. a request in another protocol version, or with more than
///    `ingest::MAX_REQUEST_ITEMS` items (no device sends that many) → 400,
///    nothing applied (`ingest::apply_request` refuses it whole);
/// 6. the items are applied (`ingest::receive_answering_first`) and the
///    answer is 200 with one result per item that was applied or refused,
///    never cached. A request that stopped at an item that found the
///    database busy is answered the same way, with the results up to
///    there. One whose device was revoked or removed while it was applied
///    is answered 401 like any request without a device; what was applied
///    before stays. The side indexes are brought up to date before the
///    answer leaves, unless another thread of the server is at work on
///    them; then, and for the scrub after a forget, the work is left
///    recorded and done after the answer (`ingest::settle_later`), which
///    tries again until nothing is recorded any more.
///
/// A failure inside the server is a 500 with a fixed text. Who is asking
/// is settled before any answer that says what this database is. The
/// device is the one the token named; nothing in the body is read for it.
fn api_sync_push<B>(req: &Request<B>, body: Option<&[u8]>, config: &ReinConfig) -> BoxedResponse {
    use crate::hub::protocol::PushRequest;
    use crate::hub::server::{devices, ingest};

    let device_id = match require_push_device(req) {
        Ok(device_id) => device_id,
        Err(response) => return response,
    };
    let Some(Ok(request)) = body.map(serde_json::from_slice::<PushRequest>) else {
        return error_response(StatusCode::BAD_REQUEST, "the body is not a push request");
    };
    // A request in another protocol version, or with more items than one
    // may hold, is refused whole by the ingest before it applies anything
    // (`ingest::apply_request`): answered 400 below.
    // Error texts can name paths and stored values: the kind is logged,
    // the text at debug.
    let failed = |step: &'static str, error: &crate::types::error::ReinError| {
        tracing::debug!(error = %error, step, "device push failed inside the server");
        tracing::warn!(
            kind = %crate::hub::admin::failure_kind(error),
            step,
            "device push failed inside the server"
        );
        error_response(StatusCode::INTERNAL_SERVER_ERROR, INTERNAL_ERROR_MESSAGE)
    };
    let Some(_slot) = take_push_slot(
        &config.resolve_db_path(),
        &device_id,
        most_pushes_in_flight(),
    ) else {
        return push_unavailable();
    };
    tokio::task::block_in_place(|| {
        let store = match config.open_store() {
            Ok(store) => store,
            Err(error) => return failed("open", &error),
        };
        let conn = store.conn();
        match crate::hub::server::missing_tables(conn) {
            Ok(missing) if missing.is_empty() => {}
            Ok(_) => return push_unavailable(),
            Err(error) => return failed("tables", &error),
        }
        match crate::hub::server::is_hub_for_write(conn) {
            Ok(true) => {}
            Ok(false) => return push_unavailable(),
            Err(error) => return failed("role", &error),
        }
        let received = match ingest::receive_answering_first(&store, config, &device_id, &request) {
            Ok(received) => received,
            // The role went between the check and the first item.
            Err(error) if error.kind() == crate::types::OpsErrorKind::Conflict => {
                return push_unavailable()
            }
            Err(error) if error.kind() == crate::types::OpsErrorKind::BadRequest => {
                return error_response(StatusCode::BAD_REQUEST, ingest::refusal_text(&error));
            }
            Err(error) => return failed("receive", &error),
        };
        // Whatever the answer: what the request left recorded for the
        // side indexes or the scrub is done once the answer is on its
        // way, and tried again until it is done. (The scrub of a forget
        // rewrites index segments, which can take seconds.)
        if !received.left.is_done() {
            ingest::settle_later(config);
        }
        // The device was revoked or removed while its request was
        // applied: the items before that stay, the rest is refused.
        if received.device_not_active {
            return push_unauthorized();
        }
        // Not after a request that stopped because the database was busy:
        // this write would wait for the same lock before the answer.
        if !received.busy {
            if let Err(error) = devices::touch_last_push(conn, &device_id) {
                tracing::debug!(error = %error, "last push time not written");
            }
        }
        match serde_json::to_value(&received.response) {
            Ok(body) => json_response_no_store(StatusCode::OK, body),
            Err(error) => failed("answer", &error.into()),
        }
    })
}

fn handle_memoir_path(
    config: &ReinConfig,
    path: &str,
    query: &std::collections::HashMap<String, String>,
) -> BoxedResponse {
    // After Phase 3, the inventory dispatcher serves:
    //   GET /api/memoirs               → memoir_list
    //   GET /api/memoirs/{name}        → memoir_show
    //   GET /api/memoirs/{name}/export → memoir_export (all formats,
    //     with IntoJson::to_raw_response picking text/plain for ascii/dot
    //     and application/json for json).
    //
    // The only path that still needs this legacy helper is
    // /api/memoirs/{name}/inspect/{concept}, which has two path parameters
    // and therefore can't bind to the single-seg path-template framework
    // (spec §Q2). v0.22+ double-seg support will fold this in.
    let rest = &path["/api/memoirs/".len()..];
    let Some(slash) = rest.find('/') else {
        return error_response(StatusCode::NOT_FOUND, "unknown memoir API endpoint");
    };
    let name = &percent_decode_lossy(&rest[..slash]);
    let sub = &rest[slash + 1..];
    if let Some(concept_rest) = sub.strip_prefix("inspect/") {
        let concept = percent_decode_lossy(concept_rest);
        let depth = match parse_bounded_usize(query, "depth", 1, 1, 8) {
            Ok(depth) => depth,
            Err(msg) => return error_response(StatusCode::BAD_REQUEST, &msg),
        };
        return api_memoir_inspect(config, name, &concept, depth);
    }
    error_response(StatusCode::NOT_FOUND, "unknown memoir API endpoint")
}

// ===========================================================================
// API handlers
// ===========================================================================

// api_stats / api_health migrated to #[op] (see ops/handlers/diagnostics.rs).
// `try_dispatch_inventory_rest` intercepts /api/stats + /api/health before the
// legacy match in `handle_api`.

fn api_oauth_clients(config: &ReinConfig) -> BoxedResponse {
    let store = match config.open_store() {
        Ok(store) => store,
        Err(err) => return internal_error_response("oauth clients: open store", &err),
    };
    match crate::auth::oauth::store::list_clients(store.conn()) {
        Ok(clients) => json_response(
            StatusCode::OK,
            json!({
                "clients": clients.into_iter().map(|client| {
                    json!({
                        "client_id": client.client_id,
                        "client_name": client.client_name,
                        "registered_at": client.registered_at,
                        "last_used_at": client.last_used_at,
                        "revoked_at": client.revoked_at,
                        "active_grants": client.active_grants,
                    })
                }).collect::<Vec<_>>()
            }),
        ),
        Err(err) => internal_error_response("oauth clients: list", &err),
    }
}

fn api_oauth_revoke_client(config: &ReinConfig, client_id: &str) -> BoxedResponse {
    let store = match config.open_store() {
        Ok(store) => store,
        Err(err) => return internal_error_response("oauth revoke: open store", &err),
    };
    match crate::auth::oauth::store::revoke_client(store.conn(), client_id) {
        Ok(()) => {
            // v0.31 candidate (R1 P2-#1): flush the bearer cache so any
            // already-cached access token for this client stops verifying
            // immediately. Without this, the revoke takes effect in SQLite
            // but cached tokens still pass `verify_bearer` for up to
            // BEARER_CACHE_TTL_SECS.
            crate::auth::oauth::bearer_cache_clear();
            json_response(StatusCode::OK, json!({ "revoked": true }))
        }
        Err(err) => internal_error_response("oauth revoke: revoke client", &err),
    }
}

fn api_activity(
    config: &ReinConfig,
    query: &std::collections::HashMap<String, String>,
) -> BoxedResponse {
    let days = match parse_bounded_i64(query, "days", 14, 1, 90) {
        Ok(days) => days,
        Err(msg) => return error_response(StatusCode::BAD_REQUEST, &msg),
    };
    let granularity = match query.get("granularity").map(|s| s.as_str()) {
        Some("hour") => "hour",
        Some("day") | None => "day",
        Some(_) => {
            return error_response(StatusCode::BAD_REQUEST, "invalid 'granularity' parameter")
        }
    };
    let store = match config.open_store() {
        Ok(s) => s,
        Err(e) => return internal_error_response("activity: open store", &e),
    };
    let conn = store.conn();
    let offset = format!("-{days} days");

    // SQL truncation expression: hour → "YYYY-MM-DD HH:00", day → "YYYY-MM-DD"
    let (trunc_expr, group_alias) = if granularity == "hour" {
        ("strftime('%Y-%m-%d %H:00', {})", "bucket")
    } else {
        ("date({})", "bucket")
    };

    let recall_sql = format!(
        "SELECT {} as {group_alias}, COUNT(*) FROM feedback_events
         WHERE event_type = 'recall_complete' AND ts >= date('now', ?1)
         GROUP BY {group_alias} ORDER BY {group_alias}",
        trunc_expr.replace("{}", "ts")
    );
    let store_sql = format!(
        "SELECT {} as {group_alias}, COUNT(*) FROM memories
         WHERE created_at >= date('now', ?1)
         GROUP BY {group_alias} ORDER BY {group_alias}",
        trunc_expr.replace("{}", "created_at")
    );

    let mut recall_stmt = match conn.prepare(&recall_sql) {
        Ok(s) => s,
        Err(e) => return internal_error_response("activity: prepare recall query", &e),
    };
    let recall_rows: Vec<(String, i64)> = recall_stmt
        .query_map(rusqlite::params![offset], |row| {
            Ok((row.get(0)?, row.get(1)?))
        })
        .ok()
        .map(|r| r.filter_map(|x| x.ok()).collect())
        .unwrap_or_default();

    let mut store_stmt = match conn.prepare(&store_sql) {
        Ok(s) => s,
        Err(e) => return internal_error_response("activity: prepare store query", &e),
    };
    let store_rows: Vec<(String, i64)> = store_stmt
        .query_map(rusqlite::params![offset], |row| {
            Ok((row.get(0)?, row.get(1)?))
        })
        .ok()
        .map(|r| r.filter_map(|x| x.ok()).collect())
        .unwrap_or_default();

    // Merge into unified series
    let mut bucket_map: std::collections::BTreeMap<String, (i64, i64)> =
        std::collections::BTreeMap::new();
    for (bucket, count) in &recall_rows {
        bucket_map.entry(bucket.clone()).or_default().0 = *count;
    }
    for (bucket, count) in &store_rows {
        bucket_map.entry(bucket.clone()).or_default().1 = *count;
    }

    let activity: Vec<serde_json::Value> = bucket_map.into_iter().map(|(date, (recalls, stores))| {
        json!({ "date": date, "recalls": recalls, "stores": stores })
    }).collect();

    json_response(
        StatusCode::OK,
        json!({ "activity": activity, "granularity": granularity }),
    )
}

/// v0.27.1 E direction (spec §7) — surface `JudgeCalibrationState` to the GUI
/// + doctor + operators. Cold-start (consumer hasn't run yet) returns the
/// zero-value shape so the GUI never sees `null` / `undefined` for the
/// numeric fields.
fn api_judge_calibration(config: &ReinConfig) -> BoxedResponse {
    // Codex R2 P2 fix — `database.path` defaults to `"auto"` (sentinel for
    // `~/.rein/memories.db`). Passing the literal opens a stray DB named
    // `auto` instead of the resolved store. Use `resolve_db_path()`
    // which expands the sentinel + honors `REIN_DB` env override.
    let store = match crate::store::SqliteStore::new(
        &config.resolve_db_path(),
        &config.embedding_model(),
        config.embedding.dimensions,
    ) {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!(target: "rein.judge", "api_judge_calibration: store open failed: {e}");
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "judge calibration store unavailable",
            );
        }
    };
    let state =
        crate::store::adaptive::AdaptiveState::restore_snapshot(store.conn()).unwrap_or_default();
    let cal = state.judge_calibration_state.unwrap_or_default();
    let observability = crate::ops::trust_measurement::collect_judge_calibration_observability(
        &store,
        config,
        chrono::Utc::now().timestamp(),
    );
    let body = json!({
        "kappa": cal.kappa,
        "runtime_vs_offline_kappa": cal.runtime_vs_offline_kappa,
        "runtime_vs_offline_kappa_synthesis": cal.runtime_vs_offline_kappa_synthesis,
        "runtime_vs_offline_kappa_concept": cal.runtime_vs_offline_kappa_concept,
        "judge_drift_alert": cal.judge_drift_alert,
        "judge_drift_alert_synthesis": cal.judge_drift_alert_synthesis,
        "judge_drift_alert_concept": cal.judge_drift_alert_concept,
        "total_offline_cron_events": cal.total_offline_cron_events,
        "last_consumed_event_id_calibration": cal.last_consumed_event_id_calibration,
        "last_computed_at": cal.last_computed_at,
        "recent_pairs_synthesis_count": cal.recent_pairs_synthesis.len(),
        "recent_pairs_concept_count": cal.recent_pairs_concept.len(),
        "recent_pairs_runtime_vs_offline_count": cal.recent_pairs_runtime_vs_offline.len(),
        "recent_pairs_runtime_vs_offline_synthesis_count": cal.recent_pairs_runtime_vs_offline_synthesis.len(),
        "recent_pairs_runtime_vs_offline_concept_count": cal.recent_pairs_runtime_vs_offline_concept.len(),
        "observability": observability,
    });
    json_response(StatusCode::OK, body)
}

/// Return process-wide intelligent_merge classifier counters for monitoring.
fn api_intelligent_merge_metrics() -> BoxedResponse {
    let (attempted, success, parse_err, http_err, stale_race) =
        crate::extract::intelligent_merge::metrics_snapshot();
    json_response(
        StatusCode::OK,
        json!({
            "attempted": attempted,
            "success": success,
            "parse_errors": parse_err,
            "http_errors": http_err,
            "stale_races": stale_race,
        }),
    )
}

/// Split a request path into segments using leading-only empty filtering.
/// The leading `/` produces an empty first token which is dropped; trailing
/// slashes are kept (they generate a trailing empty segment that causes a
/// length mismatch against templates, yielding a 404 per spec §Q3).
fn split_path_segments(path: &str) -> Vec<&str> {
    let stripped = path.trim_start_matches('/');
    if stripped.is_empty() {
        return vec![];
    }
    stripped.split('/').collect()
}

/// Attempt to match `req_segs` against `template_segs`. On full match returns
/// `Some(HashMap)` of `{ param_name → decoded_value }`. Returns `None` on any
/// mismatch (length difference, literal mismatch, or UTF-8 decode failure).
///
/// Percent-decoding happens AFTER segment split (spec §5 — decoding before
/// split would let `%2F` corrupt segment boundaries).
fn match_path_template(
    template_segs: &[crate::ops::PathSegment],
    req_segs: &[&str],
) -> Option<std::collections::HashMap<&'static str, String>> {
    if template_segs.len() != req_segs.len() {
        return None;
    }
    let mut values = std::collections::HashMap::new();
    for (tmpl, actual) in template_segs.iter().zip(req_segs.iter()) {
        match tmpl {
            crate::ops::PathSegment::Literal(lit) => {
                if *actual != *lit {
                    return None;
                }
            }
            crate::ops::PathSegment::Param(name) => {
                // Reject empty segments — an empty path segment cannot bind a
                // meaningful param value (spec: trailing slash or double slash).
                if actual.is_empty() {
                    return None;
                }
                // Percent-decode after split — spec §5 (decode before split
                // would let %2F corrupt segment boundaries).
                let decoded = percent_decode_component(actual, false)?;
                values.insert(*name, decoded);
            }
        }
    }
    Some(values)
}

async fn try_dispatch_inventory_rest<B>(
    req: &Request<B>,
    method: &Method,
    path: &str,
    uri: &hyper::Uri,
    body: Option<Bytes>,
    config: &ReinConfig,
) -> Option<BoxedResponse> {
    // Two-pass dispatch: exact match first, then template match on miss.

    // First pass: exact match — unchanged hot path.
    let exact_entry = inventory::iter::<crate::ops::OpsRestEntry>()
        .find(|e| e.method == *method && e.path_template == path);

    let (entry, path_values) = if let Some(e) = exact_entry {
        (e, std::collections::HashMap::new())
    } else {
        // Second pass: template match against entries with non-empty path_segments.
        let req_segs = split_path_segments(path);
        let template_hit = inventory::iter::<crate::ops::OpsRestEntry>()
            .filter(|e| e.method == *method && !e.path_segments.is_empty())
            .find_map(|e| match_path_template(e.path_segments, &req_segs).map(|vals| (e, vals)));
        template_hit?
    };

    // Enforce the entry's declared AuthPolicy. For requests arriving through
    // handle_api_request, auth was already enforced pre-body via resolve_route.
    // This secondary check covers requests that arrive through the body-less
    // handle_rest_request_with_body path (e.g. tests, legacy callers).
    if let Err(resp) = enforce_auth_policy(req, entry.auth_policy, config) {
        return Some(resp);
    }

    let query = uri.query().unwrap_or("").to_string();
    let runtime = std::sync::Arc::new(crate::ops::OpsRuntime::for_rest(std::sync::Arc::new(
        config.clone(),
    )));

    match (entry.invoke)(runtime, path_values, query, body).await {
        // Phase 3: ops return (status, body, content_type); inventory
        // respects whatever content-type the op emits (JSON by default via
        // the macro, or a raw content-type if the op implements
        // IntoJson::to_raw_response).
        Ok((status, body, content_type)) => Some(
            Response::builder()
                .status(status)
                .header("content-type", content_type)
                .header("x-source-code", crate::SOURCE_URL)
                .header("x-license", crate::LICENSE_SPDX)
                .body(
                    Full::new(body)
                        .map_err(|never: std::convert::Infallible| match never {})
                        .boxed(),
                )
                .unwrap_or_else(|_| {
                    error_response(StatusCode::INTERNAL_SERVER_ERROR, "build response")
                }),
        ),
        Err(e) => {
            // A1 H4 (audit 2026-04-19): honor ReinError::kind() so handlers
            // that tag BadRequest / NotFound / Forbidden / Conflict surface
            // the right HTTP status to REST clients. Pre-H4 this was a
            // hardcoded 500 regardless of error kind.
            // Server-side failures answer with a generic message.
            let status = e.kind().status_code();
            Some(kinded_error_response(entry.path_template, status, &e))
        }
    }
}

// api_doctor migrated to #[op(rest = POST /api/doctor)] in Phase 2.2
// (see ops/handlers/diagnostics.rs::doctor_fix). Legacy callers that sent
// query-string flags now send a JSON body.

/// Owner-only: return one plaintext key for the GUI eye toggle. Gated by the
/// mutation marker + owner credential in `handle_api`; `no-store` so no cache
/// keeps the body; only the credential id is logged.
fn api_providers_reveal(config: &ReinConfig, body: Option<&[u8]>) -> BoxedResponse {
    let parsed: serde_json::Value = match body.map(serde_json::from_slice) {
        Some(Ok(v)) => v,
        _ => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "expected JSON body {\"credential\": \"...\"}",
            )
        }
    };
    let Some(id) = parsed.get("credential").and_then(|v| v.as_str()) else {
        return error_response(StatusCode::BAD_REQUEST, "missing credential id");
    };
    // The owner token and the proxy token authenticate callers to this
    // server, and the hub token authenticates this device to the hub; they
    // are never provider credentials. Even if a surface's `api_key_env` is
    // pointed at one of them, this route does not hand them out.
    if matches!(
        id,
        "env:REIN_HTTP_TOKEN" | "env:REIN_PROXY_TOKEN" | "env:REIN_HUB_TOKEN"
    ) {
        return error_response(StatusCode::NOT_FOUND, "unknown or absent credential");
    }
    let report = crate::ops::handlers::providers::collect(config, None);
    let Some(cred) = report.credentials.iter().find(|c| c.id == id && c.present) else {
        return error_response(StatusCode::NOT_FOUND, "unknown or absent credential");
    };
    let value = match cred.kind.as_str() {
        "env" | "secrets_file" => id.strip_prefix("env:").and_then(|name| config.secret(name)),
        "config_file" => crate::ops::handlers::providers::config_file_key_value(config, id),
        _ => None,
    };
    let Some(value) = value else {
        return error_response(StatusCode::NOT_FOUND, "credential has no value");
    };
    tracing::info!(credential = %id, "provider credential revealed to owner");
    json_response_no_store(StatusCode::OK, json!({ "id": id, "value": value }))
}

fn api_create_session(config: &ReinConfig) -> BoxedResponse {
    match config.http_token() {
        Some(token) => {
            let secure_session_cookies = session_cookies_should_be_secure(config);
            let cookies = [
                clear_legacy_root_session_cookie_value(),
                clear_legacy_session_cookie_value(),
                session_cookie_value(&token, secure_session_cookies),
                oauth_owner_cookie_value(&token, secure_session_cookies),
            ];
            json_response_with_cookies(StatusCode::OK, json!({ "authenticated": true }), &cookies)
        }
        None => error_response(
            StatusCode::BAD_REQUEST,
            "REIN_HTTP_TOKEN is not configured on this server",
        ),
    }
}

fn api_clear_session(config: &ReinConfig) -> BoxedResponse {
    let secure_session_cookies = session_cookies_should_be_secure(config);
    let cookies = [
        clear_session_cookie_value(secure_session_cookies),
        clear_legacy_root_session_cookie_value(),
        clear_legacy_session_cookie_value(),
        clear_oauth_owner_cookie_value(secure_session_cookies),
    ];
    json_response_with_cookies(StatusCode::OK, json!({ "authenticated": false }), &cookies)
}

fn recall_synthesis_adaptive_state(
    config: &ReinConfig,
) -> (
    Option<crate::store::adaptive::AdaptiveState>,
    crate::ops::recall_synthesis::RecallSynthesisRuntimeAdoption,
) {
    let Some(store) = config.open_store().ok() else {
        return (
            None,
            crate::ops::recall_synthesis::RecallSynthesisRuntimeAdoption::uniform(0.0),
        );
    };
    let state =
        crate::store::adaptive::AdaptiveState::restore_snapshot(store.conn()).unwrap_or_default();
    let runtime_adoption = crate::ops::recall_synthesis::RecallSynthesisRuntimeAdoption {
        synthesis_gate: crate::ops::ars_tuning::parameter_policy_runtime_adoption_weight_for(
            store.conn(),
            config,
            &state,
            "synthesis_gate",
        ),
        judge_sample_rate: crate::ops::ars_tuning::parameter_policy_runtime_adoption_weight_for(
            store.conn(),
            config,
            &state,
            "judge_sample_rate",
        ),
        llm_feedback_decay: crate::ops::ars_tuning::parameter_policy_runtime_adoption_weight_for(
            store.conn(),
            config,
            &state,
            "llm_feedback_decay",
        ),
        judge_structural: crate::ops::ars_tuning::resolve_judge_structural_trust(
            store.conn(),
            config,
            crate::store::adaptive::JudgeSurface::Synthesis,
            chrono::Utc::now().timestamp(),
        ),
    };
    (Some(state), runtime_adoption)
}

fn api_recall(
    config: &ReinConfig,
    query: &std::collections::HashMap<String, String>,
) -> BoxedResponse {
    match run_recall_query(config, query, None) {
        Ok((results, request_id, synthesize_query)) => {
            // Cap B (v0.25): when ?synthesize=true is set on /api/memories,
            // run recall-time synthesis. The LLM call sits OUTSIDE any store
            // open block (results already collected) so block_in_place never
            // nests inside any store transaction guard.
            //
            // v0.26 D direction: load `AdaptiveState` so per-query gate has
            // parity with the MCP/CLI path (`ops/handlers/memory.rs:710`).
            // Without this, REST callers always fall to the global flag and
            // the per-cluster `useful_rate` signal is invisible to REST
            // recalls — the very deployments most likely to feed back
            // `synthesis_interaction` events via the GUI. Codex round 1 F-6.
            let (adaptive_state, runtime_adoption) = recall_synthesis_adaptive_state(config);
            // v0.26.1: classify the original query so the synthesis gate
            // reads the matching per-cluster bucket (parity with the
            // MCP/CLI path in `ops/handlers/memory.rs:673` which already
            // classifies for routing). The classifier is rule-based and
            // pure — no LLM cost — so calling it twice across the recall
            // pipeline is fine.
            let route =
                crate::search::classify::classify(&synthesize_query.original_query, false, false);
            let synthesis = crate::ops::recall_synthesis::run_recall_synthesis_with_policy(
                &results,
                &synthesize_query.original_query,
                config,
                synthesize_query.synthesize,
                route.query_type.synthesis_bucket_label(),
                adaptive_state.as_ref(),
                None,
                runtime_adoption,
            );
            recall_results_response(results, 0, None, &request_id, synthesis)
        }
        Err(response) => response,
    }
}

fn api_recall_stream(
    config: &ReinConfig,
    query: &std::collections::HashMap<String, String>,
) -> BoxedResponse {
    let offset = match parse_bounded_usize(query, "offset", 0, 0, 10_000) {
        Ok(offset) => offset,
        Err(msg) => return error_response(StatusCode::BAD_REQUEST, &msg),
    };
    let page_limit = match parse_bounded_usize(query, "limit", 20, 1, 100) {
        Ok(limit) => limit,
        Err(msg) => return error_response(StatusCode::BAD_REQUEST, &msg),
    };

    let fetch_limit = offset.saturating_add(page_limit).saturating_add(1);
    match run_recall_query(config, query, Some(fetch_limit)) {
        Ok((results, request_id, _)) => {
            // Synthesis intentionally NOT wired into recall_stream: paginated
            // streams are stateless across pages, and synthesizing on each
            // page would duplicate LLM cost. Callers wanting synthesis use
            // /api/memories (single-page) instead.
            recall_results_response(results, offset, Some(page_limit), &request_id, None)
        }
        Err(response) => response,
    }
}

/// Inputs the synthesis path needs that aren't already in the results tuple:
/// the original query string (for the synthesis prompt + `query` field on
/// `RecallSynthesisOutcome`) and the parsed `synthesize` flag.
struct RecallSynthesisInputs {
    original_query: String,
    synthesize: Option<bool>,
}

#[allow(clippy::result_large_err)] // BoxedResponse is already a boxed body.
fn run_recall_query(
    config: &ReinConfig,
    query: &std::collections::HashMap<String, String>,
    limit_override: Option<usize>,
) -> Result<
    (
        Vec<crate::search::recall::RecallResult>,
        String,
        RecallSynthesisInputs,
    ),
    BoxedResponse,
> {
    let q = match query.get("q") {
        Some(q) if !q.is_empty() => q.clone(),
        _ => {
            return Err(error_response(
                StatusCode::BAD_REQUEST,
                "missing 'q' query parameter",
            ))
        }
    };
    let topic = query.get("topic").map(|s| s.as_str());
    let keyword = query.get("keyword").map(|s| s.as_str());
    let limit = match limit_override {
        Some(limit) => limit,
        None => match parse_bounded_usize(query, "limit", 20, 1, 100) {
            Ok(limit) => limit,
            Err(msg) => return Err(error_response(StatusCode::BAD_REQUEST, &msg)),
        },
    };
    let from = query.get("from").and_then(|s| parse_datetime(s));
    let to = query.get("to").and_then(|s| parse_datetime_end(s));
    // Cap B (v0.25): parse ?synthesize=true|false. Anything else (or absent)
    // is treated as "not requested" — `run_recall_synthesis` returns None,
    // so the response shape stays bit-identical to pre-Cap-B for legacy
    // callers that never pass this param.
    let synthesize = query.get("synthesize").and_then(|s| match s.as_str() {
        "true" | "1" | "yes" => Some(true),
        "false" | "0" | "no" => Some(false),
        _ => None,
    });

    let store = match config.open_store() {
        Ok(s) => s,
        Err(e) => return Err(internal_error_response("recall: open store", &e)),
    };

    // Generate a request_id here so feedback submitted against this recall
    // (via `POST /api/feedback` with request_id=...) can be correlated by M1.
    // Clients observe it in the `request_id` field of the recall response.
    let request_id = ulid::Ulid::new().to_string();
    let results = crate::search::recall::recall_temporal_with_request_id(
        &store,
        config,
        &q,
        topic,
        keyword,
        limit,
        from,
        to,
        None,
        false,
        Some(request_id.clone()),
    )
    .map_err(|e| internal_error_response("recall: search", &e))?;
    Ok((
        results,
        request_id,
        RecallSynthesisInputs {
            original_query: q,
            synthesize,
        },
    ))
}

fn recall_result_to_json(r: &crate::search::recall::RecallResult) -> serde_json::Value {
    let mut memory = memory_to_json(&r.memory);
    if let Some(obj) = memory.as_object_mut() {
        obj.insert("score".to_string(), json!(r.score));
        obj.insert("confidence".to_string(), json!(r.confidence));
        obj.insert("sources_hit".to_string(), json!(r.sources_hit));
        obj.insert("evidence_count".to_string(), json!(r.evidence_count));
        obj.insert("evidence_preview".to_string(), json!(r.evidence_preview));
        // v0.26.2 (Bug #O3) + R4 F2: hand-serialize `archival_summary`
        // honoring the omit-when-None contract. `RecallResult` declares
        // `#[serde(skip_serializing_if = "Option::is_none")]` and the TS
        // type is `archival_summary?: string` — emitting literal `null`
        // for every Hot/Warm response (or when Cap C is disabled) would
        // change the wire shape for every recall and trip clients that
        // branch on property presence vs `undefined`. Only insert the
        // key when there's a real summary to surface.
        if let Some(s) = &r.archival_summary {
            obj.insert("archival_summary".to_string(), json!(s));
        }
    }
    memory
}

fn recall_results_response(
    results: Vec<crate::search::recall::RecallResult>,
    offset: usize,
    page_limit: Option<usize>,
    request_id: &str,
    synthesis: Option<crate::ops::recall_synthesis::RecallSynthesisOutcome>,
) -> BoxedResponse {
    let page = match page_limit {
        Some(limit) => {
            let end = offset.saturating_add(limit).min(results.len());
            if offset >= results.len() {
                vec![]
            } else {
                results[offset..end]
                    .iter()
                    .map(recall_result_to_json)
                    .collect::<Vec<_>>()
            }
        }
        None => results
            .iter()
            .map(recall_result_to_json)
            .collect::<Vec<_>>(),
    };

    // Cap B: serialize the synthesis outcome only if present. Pre-Cap-B
    // callers that never pass ?synthesize=true get None here, so the
    // response shape stays bit-identical (no `synthesis` field emitted).
    let synthesis_value = synthesis
        .as_ref()
        .map(|s| serde_json::to_value(s).unwrap_or(serde_json::Value::Null));

    if page_limit.is_some() {
        let end = offset.saturating_add(page.len());
        let has_more = results.len() > end;
        let next_offset = if has_more { Some(end) } else { None };
        let mut body = json!({
            "results": page,
            "count": page.len(),
            "offset": offset,
            "limit": page_limit,
            "next_offset": next_offset,
            "has_more": has_more,
            "request_id": request_id,
        });
        if let Some(s) = synthesis_value {
            if let Some(obj) = body.as_object_mut() {
                obj.insert("synthesis".to_string(), s);
            }
        }
        json_response(StatusCode::OK, body)
    } else {
        let mut body = json!({
            "results": page,
            "count": page.len(),
            "request_id": request_id,
        });
        if let Some(s) = synthesis_value {
            if let Some(obj) = body.as_object_mut() {
                obj.insert("synthesis".to_string(), s);
            }
        }
        json_response(StatusCode::OK, body)
    }
}

// api_memoirs migrated to #[op] (see ops/handlers/knowledge.rs::memoir_list).

// api_memoir_show migrated to #[op] (see ops/handlers/knowledge.rs::memoir_show).

// api_memoir_export fully migrated to #[op] (see ops/handlers/knowledge.rs::memoir_export).
// Phase 3 folded the ascii/dot text/plain branch into the inventory op via
// IntoJson::to_raw_response, so no helper remains here.

fn api_memoir_inspect(
    config: &ReinConfig,
    memoir: &str,
    concept: &str,
    depth: usize,
) -> BoxedResponse {
    let store = match config.open_store() {
        Ok(s) => s,
        Err(e) => return internal_error_response("memoir inspect: open store", &e),
    };
    match store.inspect_concept(memoir, concept, depth) {
        Ok((center, neighbors, links)) => json_response(
            StatusCode::OK,
            json!({
                "center": center,
                "neighbors": neighbors,
                "links": links,
            }),
        ),
        Err(e) => kinded_error_response("memoir inspect", e.kind().status_code(), &e),
    }
}

fn api_timeline(
    config: &ReinConfig,
    query: &std::collections::HashMap<String, String>,
) -> BoxedResponse {
    let limit = match parse_bounded_usize(query, "limit", 50, 1, 200) {
        Ok(limit) => limit,
        Err(msg) => return error_response(StatusCode::BAD_REQUEST, &msg),
    };
    let from = query.get("from").and_then(|s| parse_datetime(s));
    let to = query.get("to").and_then(|s| parse_datetime_end(s));

    let store = match config.open_store() {
        Ok(s) => s,
        Err(e) => return internal_error_response("timeline: open store", &e),
    };

    // Collect episodes in window
    let episodes = match (from, to) {
        (Some(f), Some(t)) => store.get_episodes_in_range(f, t).unwrap_or_default(),
        (Some(f), None) => store
            .get_episodes_in_range(f, chrono::Utc::now() + chrono::Duration::days(1))
            .unwrap_or_default(),
        (None, Some(t)) => store
            .get_episodes_in_range(
                chrono::DateTime::parse_from_rfc3339("2000-01-01T00:00:00Z")
                    .unwrap()
                    .with_timezone(&chrono::Utc),
                t,
            )
            .unwrap_or_default(),
        (None, None) => store.list_episodes(limit).unwrap_or_default(),
    };

    // Collect memories in the same window (respect from/to filters)
    let memories = if from.is_some() || to.is_some() {
        let from_bound = from.unwrap_or_else(|| {
            chrono::DateTime::parse_from_rfc3339("2000-01-01T00:00:00Z")
                .unwrap()
                .with_timezone(&chrono::Utc)
        });
        let to_bound = to.unwrap_or_else(|| chrono::Utc::now() + chrono::Duration::days(1));
        let mut stmt = match store.conn().prepare(
            "SELECT * FROM memories WHERE created_at >= ?1 AND created_at <= ?2 ORDER BY created_at DESC LIMIT ?3",
        ) {
            Ok(stmt) => stmt,
            Err(e) => return internal_error_response("timeline: prepare memory query", &e),
        };
        let rows = match stmt.query_map(
            rusqlite::params![from_bound.to_rfc3339(), to_bound.to_rfc3339(), limit],
            |row| {
                crate::store::sqlite::row_to_memory(row).map_err(|e| {
                    rusqlite::Error::FromSqlConversionFailure(
                        0,
                        rusqlite::types::Type::Text,
                        Box::new(e),
                    )
                })
            },
        ) {
            Ok(rows) => rows,
            Err(e) => return internal_error_response("timeline: run memory query", &e),
        };
        let memories: Vec<crate::types::Memory> = rows.filter_map(|r| r.ok()).collect();
        match store.collapse_to_canonicals(memories, limit) {
            Ok(memories) => memories,
            Err(e) => return internal_error_response("timeline: collapse to canonicals", &e),
        }
    } else {
        store.recent(limit).unwrap_or_default()
    };

    // Flatten into unified events array sorted by date descending
    let mut events: Vec<serde_json::Value> = Vec::new();
    for ep in &episodes {
        events.push(json!({
            "type": "episode",
            "id": ep.id,
            "title": ep.title,
            "outcome": ep.outcome,
            "decisions": ep.decisions,
            "created_at": ep.created_at.to_rfc3339(),
        }));
    }
    for m in &memories {
        let mut ev = memory_to_json(m);
        if let Some(obj) = ev.as_object_mut() {
            obj.insert("type".to_string(), json!("memory"));
        }
        events.push(ev);
    }
    // Sort by created_at descending
    events.sort_by(|a, b| {
        let da = a.get("created_at").and_then(|v| v.as_str()).unwrap_or("");
        let db = b.get("created_at").and_then(|v| v.as_str()).unwrap_or("");
        db.cmp(da)
    });
    events.truncate(limit);

    json_response(StatusCode::OK, json!({ "events": events }))
}

fn api_episodes(
    config: &ReinConfig,
    query: &std::collections::HashMap<String, String>,
) -> BoxedResponse {
    let limit = match parse_bounded_usize(query, "limit", 20, 1, 100) {
        Ok(limit) => limit,
        Err(msg) => return error_response(StatusCode::BAD_REQUEST, &msg),
    };
    let store = match config.open_store() {
        Ok(s) => s,
        Err(e) => return internal_error_response("episodes: open store", &e),
    };
    match store.list_episodes(limit) {
        Ok(episodes) => json_response(StatusCode::OK, json!({ "episodes": episodes })),
        Err(e) => internal_error_response("episodes: list", &e),
    }
}

fn api_artifacts(
    config: &ReinConfig,
    query: &std::collections::HashMap<String, String>,
) -> BoxedResponse {
    let page_limit = match parse_bounded_usize(query, "limit", 20, 1, 100) {
        Ok(limit) => limit,
        Err(msg) => return error_response(StatusCode::BAD_REQUEST, &msg),
    };
    let offset = match parse_bounded_usize(query, "offset", 0, 0, 10000) {
        Ok(offset) => offset,
        Err(msg) => return error_response(StatusCode::BAD_REQUEST, &msg),
    };
    let store = match config.open_store() {
        Ok(s) => s,
        Err(e) => return internal_error_response("artifacts: open store", &e),
    };

    // Pagination response shape:
    //   { artifacts, count, offset, limit, next_offset, has_more }
    // `artifacts` remains the legacy GUI field; new callers should use
    // `has_more` instead of inferring from `artifacts.length == limit`.
    let fetch_limit = page_limit.saturating_add(1);

    // Query session_artifacts table directly
    let sql = "SELECT id, artifact_kind, title, summary, source_agent, source_label, \
               turn_count, episode_id, created_at FROM session_artifacts \
               ORDER BY created_at DESC LIMIT ?1 OFFSET ?2";
    let result = store.conn().prepare(sql).and_then(|mut stmt| {
        let rows = stmt.query_map(rusqlite::params![fetch_limit, offset], |row| {
            Ok(json!({
                "id": row.get::<_, String>(0)?,
                "artifact_kind": row.get::<_, String>(1)?,
                "title": row.get::<_, Option<String>>(2)?,
                "summary": row.get::<_, Option<String>>(3)?,
                "source_agent": row.get::<_, Option<String>>(4)?,
                "source_label": row.get::<_, Option<String>>(5)?,
                "turn_count": row.get::<_, u32>(6)?,
                "episode_id": row.get::<_, Option<String>>(7)?,
                "created_at": row.get::<_, String>(8)?,
            }))
        })?;
        Ok(rows.filter_map(|r| r.ok()).collect::<Vec<_>>())
    });

    match result {
        Ok(mut artifacts) => {
            let has_more = artifacts.len() > page_limit;
            if has_more {
                artifacts.truncate(page_limit);
            }
            let next_offset = if has_more {
                Some(offset.saturating_add(artifacts.len()))
            } else {
                None
            };
            json_response(
                StatusCode::OK,
                json!({
                    "artifacts": artifacts,
                    "count": artifacts.len(),
                    "offset": offset,
                    "limit": page_limit,
                    "next_offset": next_offset,
                    "has_more": has_more,
                }),
            )
        }
        Err(e) => internal_error_response("artifacts: list", &e),
    }
}

/// Hard cap on the size of each transcript field returned by the detail endpoint.
/// Prevents unbounded memory allocation during redaction and keeps JSON responses
/// small enough for GUI consumption. Oversized bodies are truncated at a char
/// boundary and flagged via `transcript_truncated`.
const MAX_ARTIFACT_RESPONSE_BYTES: usize = 2 * 1024 * 1024;

fn cap_for_redaction(s: &str) -> (String, bool) {
    if s.len() <= MAX_ARTIFACT_RESPONSE_BYTES {
        return (s.to_string(), false);
    }
    // Truncate at a char boundary to preserve UTF-8 validity.
    let mut end = MAX_ARTIFACT_RESPONSE_BYTES;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    (s[..end].to_string(), true)
}

fn api_artifact_detail(
    config: &ReinConfig,
    id: &str,
    query: &std::collections::HashMap<String, String>,
) -> BoxedResponse {
    let store = match config.open_store() {
        Ok(s) => s,
        Err(e) => return internal_error_response("artifact detail: open store", &e),
    };
    let include_transcript = matches!(
        query.get("include_transcript").map(|v| v.as_str()),
        Some("true")
    );
    let sql = "SELECT id, schema_version, artifact_kind, session_id, title, summary, \
               source_agent, source_label, is_subagent, started_at, ended_at, \
               turn_count, transcript_text, transcript_json, episode_id, created_at \
               FROM session_artifacts WHERE id = ?1";
    let result = store.conn().query_row(sql, rusqlite::params![id], |row| {
        let transcript_text: String = row.get(12)?;
        let transcript_json_raw: Option<String> = row.get(13)?;

        // Only materialize + redact transcripts when the caller asked for them.
        // Otherwise omit both fields entirely to avoid leaking raw bodies.
        let (transcript_text_out, transcript_json_out, transcript_truncated) = if include_transcript
        {
            let (capped_text, text_truncated) = cap_for_redaction(&transcript_text);
            let redacted_text = crate::extract::hooks::parsing::redact_secrets(&capped_text);
            let (redacted_json, json_truncated) = match transcript_json_raw {
                Some(raw) => {
                    let (capped, t) = cap_for_redaction(&raw);
                    (
                        Some(crate::extract::hooks::parsing::redact_secrets(&capped)),
                        t,
                    )
                }
                None => (None, false),
            };
            (
                Some(redacted_text),
                redacted_json,
                text_truncated || json_truncated,
            )
        } else {
            (None, None, false)
        };

        Ok(json!({
            "id": row.get::<_, String>(0)?,
            "schema_version": row.get::<_, i32>(1)?,
            "artifact_kind": row.get::<_, String>(2)?,
            "session_id": row.get::<_, Option<String>>(3)?,
            "title": row.get::<_, Option<String>>(4)?,
            "summary": row.get::<_, Option<String>>(5)?,
            "source_agent": row.get::<_, Option<String>>(6)?,
            "source_label": row.get::<_, Option<String>>(7)?,
            "is_subagent": row.get::<_, bool>(8)?,
            "started_at": row.get::<_, Option<String>>(9)?,
            "ended_at": row.get::<_, Option<String>>(10)?,
            "turn_count": row.get::<_, u32>(11)?,
            "transcript_text": transcript_text_out,
            "transcript_available": !transcript_text.trim().is_empty(),
            "transcript_json": transcript_json_out,
            "transcript_truncated": transcript_truncated,
            "episode_id": row.get::<_, Option<String>>(14)?,
            "created_at": row.get::<_, String>(15)?,
        }))
    });

    match result {
        Ok(artifact) => json_response(StatusCode::OK, artifact),
        Err(_) => error_response(StatusCode::NOT_FOUND, "artifact not found"),
    }
}

// ===========================================================================
// Helpers
// ===========================================================================

pub(crate) fn memory_to_json(m: &crate::types::Memory) -> serde_json::Value {
    let summary_short: String = m.summary.chars().take(110).collect();
    json!({
        "id": m.id,
        "layer": format!("{}", m.layer),
        "topic": m.topic,
        "summary": m.summary,
        "summary_short": summary_short,
        "content": m.content,
        "keywords": m.keywords,
        "importance": format!("{}", m.importance),
        "source": format!("{}", m.source),
        "strength": m.strength,
        "decay_lambda": m.decay_lambda,
        "tier": format!("{}", m.tier),
        "cluster_id": m.cluster_id,
        "access_count": m.access_count,
        "canonical_id": m.canonical_id,
        "support_count": m.support_count,
        "merge_count": m.merge_count,
        "dedup_confidence": m.dedup_confidence,
        "source_diversity": m.source_diversity,
        "contradiction_score": m.contradiction_score,
        "status": format!("{}", m.status),
        "related_ids": m.related_ids,
        "concept_ids": m.concept_ids,
        "superseded_by": m.superseded_by,
        "created_at": m.created_at.to_rfc3339(),
        "updated_at": m.updated_at.to_rfc3339(),
        "last_accessed": m.last_accessed.to_rfc3339(),
    })
}

fn parse_datetime(s: &str) -> Option<chrono::DateTime<chrono::Utc>> {
    chrono::DateTime::parse_from_rfc3339(s)
        .ok()
        .map(|dt| dt.with_timezone(&chrono::Utc))
        .or_else(|| {
            chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d")
                .ok()
                .and_then(|d| d.and_hms_opt(0, 0, 0))
                .map(|dt| dt.and_utc())
        })
}

fn parse_datetime_end(s: &str) -> Option<chrono::DateTime<chrono::Utc>> {
    chrono::DateTime::parse_from_rfc3339(s)
        .ok()
        .map(|dt| dt.with_timezone(&chrono::Utc))
        .or_else(|| {
            chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d")
                .ok()
                .and_then(|d| d.and_hms_opt(23, 59, 59))
                .map(|dt| dt.and_utc())
        })
}

// ===========================================================================
// GUI static file serving
// ===========================================================================

#[cfg(feature = "gui")]
#[derive(rust_embed::Embed)]
#[folder = "gui/dist"]
struct GuiAssets;

/// The embedded asset a GUI request path names. A request whose target is
/// not origin-form (for example `CONNECT host:port`) has an empty path, so
/// the leading slash is stripped only when it is there.
#[cfg_attr(not(feature = "gui"), allow(dead_code))]
fn gui_asset_path(path: &str) -> &str {
    match path.strip_prefix('/').unwrap_or(path) {
        "" => "index.html",
        rest => rest,
    }
}

fn serve_gui(#[allow(unused)] path: &str) -> BoxedResponse {
    #[cfg(feature = "gui")]
    {
        let file_path = gui_asset_path(path);
        if let Some(content) = GuiAssets::get(file_path) {
            let mime = mime_from_path(file_path);
            return gui_response_builder(mime)
                .body(
                    Full::new(Bytes::from(content.data.to_vec()))
                        .map_err(|never: std::convert::Infallible| match never {})
                        .boxed(),
                )
                .unwrap_or_else(|_| {
                    json_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        json!({"error": "build response failed"}),
                    )
                });
        }
        // SPA fallback: serve index.html for client-side routing
        if let Some(index) = GuiAssets::get("index.html") {
            return gui_response_builder("text/html")
                .body(
                    Full::new(Bytes::from(index.data.to_vec()))
                        .map_err(|never: std::convert::Infallible| match never {})
                        .boxed(),
                )
                .unwrap_or_else(|_| {
                    json_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        json!({"error": "build response failed"}),
                    )
                });
        }
    }
    error_response(
        StatusCode::NOT_FOUND,
        "GUI not available (build with --features gui)",
    )
}

/// Builder for SPA responses with hardened security headers. Blocks
/// clickjacking (X-Frame-Options), MIME sniffing, and third-party script/
/// resource inclusion via a tight CSP suitable for the embedded SPA.
#[cfg(feature = "gui")]
fn gui_response_builder(mime: &'static str) -> hyper::http::response::Builder {
    Response::builder()
        .status(200)
        .header("content-type", mime)
        .header(
            "content-security-policy",
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; \
             img-src 'self' data:; font-src 'self' data:; connect-src 'self'; \
             frame-ancestors 'none'; base-uri 'self'; form-action 'self'",
        )
        .header("x-frame-options", "DENY")
        .header("x-content-type-options", "nosniff")
        .header("referrer-policy", "no-referrer")
        // AGPL §13: even SPA static-asset responses carry the source pointer
        // so a curl user pulling the GUI from a network deployment sees it.
        .header("x-source-code", crate::SOURCE_URL)
        .header("x-license", crate::LICENSE_SPDX)
}

#[cfg(feature = "gui")]
fn mime_from_path(path: &str) -> &'static str {
    if path.ends_with(".html") {
        "text/html"
    } else if path.ends_with(".js") {
        "application/javascript"
    } else if path.ends_with(".css") {
        "text/css"
    } else if path.ends_with(".json") {
        "application/json"
    } else if path.ends_with(".svg") {
        "image/svg+xml"
    } else if path.ends_with(".png") {
        "image/png"
    } else if path.ends_with(".ico") {
        "image/x-icon"
    } else if path.ends_with(".woff2") {
        "font/woff2"
    } else if path.ends_with(".woff") {
        "font/woff"
    } else {
        "application/octet-stream"
    }
}

#[cfg(test)]
mod tests {

    /// A request with an empty path, such as `CONNECT localhost:8680`,
    /// names the index page; it must not slice past the end of the path.
    #[test]
    fn gui_asset_path_handles_an_empty_path() {
        assert_eq!(super::gui_asset_path(""), "index.html");
        assert_eq!(super::gui_asset_path("/"), "index.html");
        assert_eq!(super::gui_asset_path("/assets/app.js"), "assets/app.js");
        assert_eq!(super::gui_asset_path("localhost:8680"), "localhost:8680");
        let _ = super::serve_gui("");
    }

    /// A failure inside the server is logged at WARN by its handler and
    /// step only. The error's text, which can name a path, SQL or a stored
    /// value, is at DEBUG.
    #[test]
    fn a_failure_inside_the_server_logs_no_error_text_at_warn() {
        let logged_at = |level: tracing::Level| -> String {
            let captured = crate::hub::tests::Captured::default();
            let capture = tracing::Dispatch::new(
                tracing_subscriber::fmt()
                    .with_max_level(level)
                    .with_ansi(false)
                    .with_writer(captured.clone())
                    .finish(),
            );
            // A second dispatcher, as in the hub's log tests: with only
            // one, a call site another test saw first can stay disabled.
            let _second = tracing::Dispatch::new(tracing_subscriber::registry());
            tracing::dispatcher::with_default(&capture, || {
                let secret = "unable to open /a-test/home/memories.db";
                let plain = internal_error_response("recall.open", &secret);
                assert_eq!(plain.status(), StatusCode::INTERNAL_SERVER_ERROR);
                let kinded =
                    kinded_error_response("store.write", StatusCode::SERVICE_UNAVAILABLE, &secret);
                assert_eq!(kinded.status(), StatusCode::SERVICE_UNAVAILABLE);
            });
            let log = captured.0.lock().unwrap().clone();
            String::from_utf8(log).unwrap()
        };
        let warn = logged_at(tracing::Level::WARN);
        assert!(
            warn.contains("recall.open") && warn.contains("store.write"),
            "{warn}"
        );
        assert!(!warn.contains("memories.db"), "{warn}");
        assert!(!warn.contains("unable to open"), "{warn}");
        let debug = logged_at(tracing::Level::DEBUG);
        assert!(debug.contains("memories.db"), "{debug}");
    }

    /// A request body of which nothing ever arrives.
    struct NeverArrives;

    impl hyper::body::Body for NeverArrives {
        type Data = Bytes;
        type Error = std::convert::Infallible;

        fn poll_frame(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Option<Result<hyper::body::Frame<Bytes>, Self::Error>>> {
            std::task::Poll::Pending
        }
    }

    /// `DELETE /api/session` is open to any caller under every policy and
    /// uses no body: it is answered without waiting for one, with the
    /// marker (200) and without it (403).
    #[tokio::test]
    async fn clearing_the_session_does_not_wait_for_a_body() {
        let config = ReinConfig::default();
        for (marker, expected) in [(false, StatusCode::FORBIDDEN), (true, StatusCode::OK)] {
            let mut req = Request::builder()
                .method(Method::DELETE)
                .uri("/api/session")
                .body(NeverArrives)
                .unwrap();
            if marker {
                req.headers_mut().insert(
                    "x-rein-action",
                    hyper::header::HeaderValue::from_static("1"),
                );
            }
            let response = tokio::time::timeout(
                std::time::Duration::from_secs(2),
                handle_api_request(req, &config),
            )
            .await
            .expect("answered without waiting for the body");
            assert_eq!(response.status(), expected, "marker: {marker}");
        }
    }

    /// `POST /api/oauth/clients/revoke` names no client: it is no route,
    /// and is answered like any path that is none, whoever asks. (Its
    /// prefix and suffix overlap by the slash.)
    #[tokio::test]
    async fn a_revoke_path_without_a_client_id_is_not_a_route() {
        assert_eq!(
            oauth_client_to_revoke("/api/oauth/clients/abc/revoke"),
            Some("abc")
        );
        assert_eq!(oauth_client_to_revoke("/api/oauth/clients/revoke"), None);
        assert_eq!(
            oauth_client_to_revoke("/api/oauth/clients//revoke"),
            Some("")
        );
        assert_eq!(oauth_client_to_revoke("/api/oauth/clients/abc"), None);

        let dir = tempfile::tempdir().unwrap();
        let mut config = ReinConfig::default();
        config.database.path = dir.path().join("m.db").to_string_lossy().into_owned();
        config.secrets.insert(
            "REIN_HTTP_TOKEN".to_string(),
            "owner-token-3f2a".to_string(),
        );
        let req = hyper::Request::builder()
            .method(hyper::Method::POST)
            .uri("/api/oauth/clients/revoke")
            .header("x-rein-action", "1")
            .header("authorization", "Bearer owner-token-3f2a")
            .body(http_body_util::Empty::<Bytes>::new())
            .unwrap();
        let response = handle_api_request(req, &config).await;
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    /// One push per device and database at a time, and no more than
    /// `most` per database; a slot that is dropped is free again.
    #[test]
    fn a_push_slot_is_one_per_device_and_bounded_per_database() {
        let here = std::path::Path::new("/a-test/slots-here.db");
        let there = std::path::Path::new("/a-test/slots-there.db");
        let first = take_push_slot(here, "device-a", 2).expect("free");
        assert!(take_push_slot(here, "device-a", 2).is_none(), "in flight");
        let second = take_push_slot(here, "device-b", 2).expect("another device");
        assert!(take_push_slot(here, "device-c", 2).is_none(), "the bound");
        let elsewhere = take_push_slot(there, "device-a", 2).expect("another database");
        drop(first);
        let third = take_push_slot(here, "device-c", 2).expect("a slot came free");
        drop((second, third, elsewhere));
        assert!(take_push_slot(here, "device-a", 1).is_some());
        // Two at least, whatever the machine: one core, or none reported.
        assert_eq!(most_pushes_for(Some(1)), 2);
        assert_eq!(most_pushes_for(None), 2);
        assert_eq!(most_pushes_for(Some(2)), 2);
        assert_eq!(most_pushes_for(Some(12)), 12);
        assert!(most_pushes_in_flight() >= 2);
    }

    use super::*;
    use crate::store::SqliteStore;
    use crate::types::MemoryStore;
    use crate::types::{
        Importance, Memory, MemoryLayer, MemoryStatus, MemoryTier, SessionArtifact, Source,
    };
    use chrono::Utc;
    use hyper::Request;
    use tempfile::tempdir;

    // ---- H3 auth policy dispatch tests ----

    fn req_with<B: Default>(header: Option<(&str, &str)>) -> Request<B> {
        let mut builder = Request::builder().uri("/api/x");
        if let Some((k, v)) = header {
            builder = builder.header(k, v);
        }
        builder.body(B::default()).unwrap()
    }

    #[test]
    fn constant_time_eq_matches_proxy_digest_style() {
        assert!(constant_time_eq("secret-token", "secret-token"));
        assert!(!constant_time_eq("secret-token", "secret"));
        assert!(!constant_time_eq("secret-token", "secret-token-longer"));
    }

    #[test]
    fn enforce_auth_public_always_passes() {
        let req: Request<String> = req_with(None);
        let config = ReinConfig::default();
        assert!(enforce_auth_policy(&req, crate::ops::AuthPolicy::Public, &config).is_ok());
    }

    #[test]
    fn enforce_auth_mutation_marker_rejects_missing_header() {
        let req: Request<String> = req_with(None);
        let config = ReinConfig::default();
        let result = enforce_auth_policy(&req, crate::ops::AuthPolicy::MutationMarker, &config);
        assert!(
            result.is_err(),
            "missing x-rein-action: 1 header must be rejected"
        );
    }

    #[test]
    fn enforce_auth_mutation_marker_accepts_correct_header() {
        let req: Request<String> = req_with(Some(("x-rein-action", "1")));
        let config = ReinConfig::default();
        let result = enforce_auth_policy(&req, crate::ops::AuthPolicy::MutationMarker, &config);
        assert!(result.is_ok(), "x-rein-action: 1 must pass the gate");
    }

    #[test]
    #[serial_test::serial(rein_http_token_env)]
    fn enforce_auth_read_token_is_permissive_when_env_unset() {
        // Dev-mode behavior: unset REIN_HTTP_TOKEN → read_token is effectively
        // public. The #[serial] attribute serializes against other tests that
        // touch the same env var (Codex 2026-04-19 audit flagged this as a
        // flake risk without explicit serialization).
        let original = std::env::var("REIN_HTTP_TOKEN").ok();
        // SAFETY: test-only temporary manipulation, serialized via
        // #[serial(rein_http_token_env)] — no parallel test can observe.
        unsafe {
            std::env::remove_var("REIN_HTTP_TOKEN");
        }

        let req: Request<String> = req_with(None);
        let config = ReinConfig::default();
        let result = enforce_auth_policy(&req, crate::ops::AuthPolicy::ReadToken, &config);

        // Restore before asserting so a failing assert still leaves env clean.
        if let Some(v) = original {
            unsafe {
                std::env::set_var("REIN_HTTP_TOKEN", v);
            }
        }

        assert!(
            result.is_ok(),
            "read_token must be permissive when REIN_HTTP_TOKEN is unset"
        );
    }

    #[test]
    #[serial_test::serial(rein_http_token_env)]
    fn enforce_auth_read_token_accepts_bearer_and_cookie_auth() {
        let original = std::env::var("REIN_HTTP_TOKEN").ok();
        unsafe {
            std::env::set_var("REIN_HTTP_TOKEN", "secret-token");
        }

        let bearer_req: Request<String> = req_with(Some(("authorization", "Bearer secret-token")));
        let config = ReinConfig::default();
        assert!(
            enforce_auth_policy(&bearer_req, crate::ops::AuthPolicy::ReadToken, &config).is_ok(),
            "Bearer auth should satisfy read_token policy"
        );

        let cookie_req = Request::builder()
            .uri("/api/x")
            .header("cookie", "rein_http_token=secret-token")
            .body(String::new())
            .unwrap();
        assert!(
            enforce_auth_policy(&cookie_req, crate::ops::AuthPolicy::ReadToken, &config).is_ok(),
            "session cookie should satisfy read_token policy"
        );

        match original {
            Some(v) => unsafe {
                std::env::set_var("REIN_HTTP_TOKEN", v);
            },
            None => unsafe {
                std::env::remove_var("REIN_HTTP_TOKEN");
            },
        }
    }

    #[test]
    #[serial_test::serial(rein_http_token_env)]
    fn enforce_auth_read_token_rejects_wrong_length_values() {
        let original = std::env::var("REIN_HTTP_TOKEN").ok();
        unsafe {
            std::env::set_var("REIN_HTTP_TOKEN", "secret-token");
        }

        let short_req: Request<String> = req_with(Some(("x-rein-token", "secret")));
        let config = ReinConfig::default();
        assert!(
            enforce_auth_policy(&short_req, crate::ops::AuthPolicy::ReadToken, &config).is_err(),
            "short x-rein-token must be rejected"
        );

        let long_bearer: Request<String> =
            req_with(Some(("authorization", "Bearer secret-token-longer")));
        assert!(
            enforce_auth_policy(&long_bearer, crate::ops::AuthPolicy::ReadToken, &config).is_err(),
            "wrong-length bearer token must be rejected"
        );

        match original {
            Some(v) => unsafe {
                std::env::set_var("REIN_HTTP_TOKEN", v);
            },
            None => unsafe {
                std::env::remove_var("REIN_HTTP_TOKEN");
            },
        }
    }

    #[test]
    #[serial_test::serial(rein_http_token_env)]
    fn explicit_public_policy_makes_read_token_gate_noop() {
        let original = std::env::var("REIN_HTTP_TOKEN").ok();
        unsafe {
            std::env::set_var("REIN_HTTP_TOKEN", "secret-token");
        }
        let req: Request<String> = req_with(None);
        let mut config = ReinConfig::default();
        config.server.auth = Some(crate::config::AuthPolicyConfig::Public);

        let result = enforce_auth_policy(&req, crate::ops::AuthPolicy::ReadToken, &config);

        match original {
            Some(v) => unsafe {
                std::env::set_var("REIN_HTTP_TOKEN", v);
            },
            None => unsafe {
                std::env::remove_var("REIN_HTTP_TOKEN");
            },
        }
        assert!(
            result.is_ok(),
            "explicit public policy should prevent inherited REIN_HTTP_TOKEN from gating REST reads"
        );
    }

    #[test]
    fn oauth_policy_accepts_oauth_bearer_for_read_token_routes() {
        let dir = tempdir().unwrap();
        let mut config = test_config(&dir.path().join("oauth-read-token.db"));
        config.server.auth = Some(crate::config::AuthPolicyConfig::OAuth);
        let store = config.open_store().expect("open store");
        let client = crate::auth::oauth::store::register_client(
            store.conn(),
            crate::auth::oauth::store::RegisterClientInput {
                client_name: "claude.ai".to_string(),
                redirect_uris: vec!["https://claude.ai/callback".to_string()],
                grant_types: vec![
                    "authorization_code".to_string(),
                    "refresh_token".to_string(),
                ],
                token_endpoint_auth_method: "none".to_string(),
            },
        )
        .expect("register client");
        let key = crate::auth::oauth::store::current_signing_key(store.conn())
            .expect("current signing key");
        let now = Utc::now().timestamp();
        let jti = ulid::Ulid::new().to_string();
        let access_token = crate::auth::oauth::jwt::sign_access_token(
            &key.kid,
            &key.secret_hex,
            &client.client_id,
            &jti,
            now,
            3600,
        )
        .expect("sign access token");
        crate::auth::oauth::store::insert_grant(
            store.conn(),
            crate::auth::oauth::store::InsertGrantInput {
                client_id: client.client_id,
                access_token_jti: jti,
                access_expires_at: now + 3600,
                refresh_token: "refresh-for-read-token".to_string(),
                refresh_expires_at: now + 86_400,
            },
        )
        .expect("insert grant");
        drop(store);
        let req = Request::builder()
            .uri("/api/version")
            .header("authorization", format!("Bearer {access_token}"))
            .body(String::new())
            .unwrap();

        let result = enforce_auth_policy(&req, crate::ops::AuthPolicy::ReadToken, &config);

        assert!(
            result.is_ok(),
            "OAuth bearer accepted by the outer HTTP auth gate must also satisfy REST ReadToken"
        );
    }

    #[tokio::test]
    #[serial_test::serial(rein_http_token_env)]
    async fn owner_token_gate_requires_configured_matching_token() {
        let _guard = env_lock().lock().await;
        let original = std::env::var("REIN_HTTP_TOKEN").ok();
        unsafe {
            std::env::set_var("REIN_HTTP_TOKEN", "owner-secret");
        }

        let missing: Request<String> = req_with(None);
        assert!(require_owner_token(&ReinConfig::default(), &missing).is_err());

        let ok: Request<String> = req_with(Some(("authorization", "Bearer owner-secret")));
        assert!(require_owner_token(&ReinConfig::default(), &ok).is_ok());

        unsafe {
            std::env::remove_var("REIN_HTTP_TOKEN");
        }
        let unset: Request<String> = req_with(None);
        assert!(require_owner_token(&ReinConfig::default(), &unset).is_err());

        match original {
            Some(v) => unsafe {
                std::env::set_var("REIN_HTTP_TOKEN", v);
            },
            None => unsafe {
                std::env::remove_var("REIN_HTTP_TOKEN");
            },
        }
    }

    fn test_memory(id: &str, summary: &str, content: &str) -> Memory {
        Memory {
            id: id.to_string(),
            layer: MemoryLayer::LTM,
            topic: "streaming".to_string(),
            summary: summary.to_string(),
            content: content.to_string(),
            keywords: vec!["recall".to_string()],
            importance: Importance::High,
            source: Source::Manual,
            strength: 1.0,
            decay_lambda: 0.06,
            access_count: 0,
            superseded_by: None,
            canonical_id: None,
            support_count: 1,
            merge_count: 0,
            dedup_confidence: 1.0,
            source_diversity: 1.0,
            contradiction_score: 0.0,
            related_ids: vec![],
            concept_ids: vec![],
            status: MemoryStatus::Active,
            embedding: None,
            tier: MemoryTier::Warm,
            cluster_id: None,
            archival_summary: None,
            archival_summary_at: None,
            archival_summary_version: None,
            created_at: Utc::now(),
            updated_at: Utc::now(),
            last_accessed: Utc::now(),
        }
    }

    fn test_config(db_path: &std::path::Path) -> ReinConfig {
        let mut config = ReinConfig::default();
        config.database.path = db_path.to_string_lossy().to_string();
        config.embedding.provider = "none".to_string();
        config.query_expansion.provider = "none".to_string();
        config.sync.supermemory_enabled = false;
        config.sync.auto_memory_enabled = false;
        config
    }

    async fn read_json(response: BoxedResponse) -> serde_json::Value {
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        serde_json::from_slice(&bytes).unwrap()
    }

    // The owner token stored in the secrets file (no environment variable)
    // gates every route the environment variable gates: a missing or wrong
    // credential is rejected, the right one is accepted, and surrounding
    // whitespace in the stored value does not matter.
    #[tokio::test]
    #[serial_test::serial(rein_http_token_env)]
    async fn owner_token_from_the_secrets_file_gates_owner_and_read_routes() {
        let _guard = env_lock().lock().await;
        let original = std::env::var("REIN_HTTP_TOKEN").ok();
        unsafe {
            std::env::remove_var("REIN_HTTP_TOKEN");
        }
        let dir = tempdir().unwrap();
        let mut config = test_config(&dir.path().join("owner-token-file.db"));
        config
            .secrets
            .insert("REIN_HTTP_TOKEN".into(), "  file-owner-secret \n".into());

        let request = |method: &str, uri: &str, bearer: Option<&str>| {
            let mut builder = Request::builder().method(method).uri(uri);
            if method == "POST" {
                builder = builder.header("x-rein-action", "1");
            }
            if let Some(token) = bearer {
                builder = builder.header("authorization", format!("Bearer {token}"));
            }
            builder.body(()).unwrap()
        };
        async fn status(req: Request<()>, config: &ReinConfig) -> StatusCode {
            handle_rest_request(&req, config).await.unwrap().status()
        }

        // Owner-only route.
        for bearer in [None, Some("wrong-secret"), Some("")] {
            assert_eq!(
                status(request("GET", "/api/oauth/clients", bearer), &config).await,
                StatusCode::UNAUTHORIZED,
                "{bearer:?}"
            );
        }
        assert_eq!(
            status(
                request("GET", "/api/oauth/clients", Some("file-owner-secret")),
                &config
            )
            .await,
            StatusCode::OK
        );

        // Protected-read route.
        assert_eq!(
            status(request("GET", "/api/artifacts", None), &config).await,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            status(
                request("GET", "/api/artifacts", Some("wrong-secret")),
                &config
            )
            .await,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            status(
                request("GET", "/api/artifacts", Some("file-owner-secret")),
                &config
            )
            .await,
            StatusCode::OK
        );

        // Session cookie creation.
        let denied = handle_rest_request(&request("POST", "/api/session", None), &config)
            .await
            .unwrap();
        assert_eq!(denied.status(), StatusCode::UNAUTHORIZED);
        assert!(denied.headers().get(hyper::header::SET_COOKIE).is_none());
        let granted = handle_rest_request(
            &request("POST", "/api/session", Some("file-owner-secret")),
            &config,
        )
        .await
        .unwrap();
        assert_eq!(granted.status(), StatusCode::OK);
        assert!(granted.headers().get(hyper::header::SET_COOKIE).is_some());

        // No token anywhere: owner routes stay closed.
        config.secrets.clear();
        assert_eq!(
            status(
                request("GET", "/api/oauth/clients", Some("file-owner-secret")),
                &config
            )
            .await,
            StatusCode::UNAUTHORIZED
        );

        if let Some(v) = original {
            unsafe {
                std::env::set_var("REIN_HTTP_TOKEN", v);
            }
        }
    }

    // The reveal route hands out provider credentials only: never the owner
    // token, even when a surface's `api_key_env` is pointed at it.
    #[test]
    fn reveal_refuses_the_owner_and_proxy_tokens() {
        let mut config = ReinConfig::default();
        config
            .secrets
            .insert("REIN_HTTP_TOKEN".into(), "file-owner-secret".into());
        config.embedding.google.api_key_env = Some("REIN_HTTP_TOKEN".into());
        for id in ["env:REIN_HTTP_TOKEN", "env:REIN_PROXY_TOKEN"] {
            let body = serde_json::to_vec(&json!({ "credential": id })).unwrap();
            let response = api_providers_reveal(&config, Some(&body));
            assert_eq!(response.status(), StatusCode::NOT_FOUND, "{id}");
        }
    }

    // Nor the hub token: it authenticates this device to the hub.
    #[test]
    fn reveal_refuses_the_hub_token_like_the_owner_and_proxy_tokens() {
        let mut config = ReinConfig::default();
        config
            .secrets
            .insert("REIN_HUB_TOKEN".into(), "hubtok-TESTVALUE-0000-3f2a".into());
        config
            .secrets
            .insert("REIN_HTTP_TOKEN".into(), "file-owner-secret".into());
        // Listed, so only the refusal keeps it from being handed out.
        assert!(crate::ops::handlers::providers::collect(&config, None)
            .credentials
            .iter()
            .any(|c| c.id == "env:REIN_HUB_TOKEN" && c.present));
        let reveal = |id: &str| {
            let body = serde_json::to_vec(&json!({ "credential": id })).unwrap();
            api_providers_reveal(&config, Some(&body))
        };
        let hub = reveal("env:REIN_HUB_TOKEN");
        let owner = reveal("env:REIN_HTTP_TOKEN");
        assert_eq!(hub.status(), StatusCode::NOT_FOUND);
        assert_eq!(hub.status(), owner.status());
        assert_eq!(
            hub.headers().get(hyper::header::CONTENT_TYPE),
            owner.headers().get(hyper::header::CONTENT_TYPE)
        );
        assert_eq!(
            format!("{:?}", hub.headers()),
            format!("{:?}", owner.headers()),
            "the same response as for the owner token"
        );
    }

    #[tokio::test]
    #[serial_test::serial(rein_http_token_env)]
    async fn oauth_admin_and_session_endpoints_require_owner_token() {
        let _guard = env_lock().lock().await;
        let original = std::env::var("REIN_HTTP_TOKEN").ok();
        unsafe {
            std::env::set_var("REIN_HTTP_TOKEN", "owner-secret");
        }
        let dir = tempdir().unwrap();
        let config = test_config(&dir.path().join("oauth-admin.db"));

        let clients_missing = Request::builder()
            .method("GET")
            .uri("/api/oauth/clients")
            .body(())
            .unwrap();
        assert_eq!(
            handle_rest_request(&clients_missing, &config)
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED
        );

        let clients_ok = Request::builder()
            .method("GET")
            .uri("/api/oauth/clients")
            .header("authorization", "Bearer owner-secret")
            .body(())
            .unwrap();
        assert_eq!(
            handle_rest_request(&clients_ok, &config)
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );

        let clients_cookie_ok = Request::builder()
            .method("GET")
            .uri("/api/oauth/clients")
            .header(
                hyper::header::COOKIE,
                "rein_http_token=stale-secret; theme=dark; rein_http_token=owner-secret",
            )
            .body(())
            .unwrap();
        assert_eq!(
            handle_rest_request(&clients_cookie_ok, &config)
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );

        let session_missing = Request::builder()
            .method("POST")
            .uri("/api/session")
            .header("x-rein-action", "1")
            .body(())
            .unwrap();
        let response = handle_rest_request(&session_missing, &config)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        assert!(response.headers().get(hyper::header::SET_COOKIE).is_none());

        let session_ok = Request::builder()
            .method("POST")
            .uri("/api/session")
            .header("x-rein-action", "1")
            .header("authorization", "Bearer owner-secret")
            .body(())
            .unwrap();
        let response = handle_rest_request(&session_ok, &config).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let session_cookies: Vec<&str> = response
            .headers()
            .get_all(hyper::header::SET_COOKIE)
            .iter()
            .filter_map(|value| value.to_str().ok())
            .collect();
        assert!(session_cookies
            .iter()
            .any(|value| value.contains("rein_http_token=owner-secret")
                && value.contains("SameSite=Strict")
                && value.contains("Path=/api")));
        assert!(session_cookies.iter().any(|value| value
            .contains("rein_oauth_owner=owner-secret")
            && value.contains("SameSite=Lax")
            && value.contains("Path=/oauth/authorize")
            && value.contains("Max-Age=600")));
        assert!(session_cookies
            .iter()
            .any(|value| value.contains("rein_http_token=")
                && value.contains("Path=/")
                && value.contains("Max-Age=0")));
        assert!(session_cookies
            .iter()
            .any(|value| value.contains("rein_http_token=")
                && value.contains("Path=/api/")
                && value.contains("Max-Age=0")));

        let session_clear = Request::builder()
            .method("DELETE")
            .uri("/api/session")
            .header("x-rein-action", "1")
            .body(())
            .unwrap();
        let response = handle_rest_request(&session_clear, &config).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let clear_cookies: Vec<&str> = response
            .headers()
            .get_all(hyper::header::SET_COOKIE)
            .iter()
            .filter_map(|value| value.to_str().ok())
            .collect();
        assert!(clear_cookies
            .iter()
            .any(|value| value.contains("Path=/;") && value.contains("Max-Age=0")));
        assert!(clear_cookies
            .iter()
            .any(|value| value.contains("Path=/api;") && value.contains("Max-Age=0")));
        assert!(clear_cookies
            .iter()
            .any(|value| value.contains("Path=/api/") && value.contains("Max-Age=0")));
        assert!(clear_cookies
            .iter()
            .any(|value| value.contains("rein_oauth_owner=")
                && value.contains("Path=/oauth/authorize")
                && value.contains("Max-Age=0")));

        match original {
            Some(v) => unsafe {
                std::env::set_var("REIN_HTTP_TOKEN", v);
            },
            None => unsafe {
                std::env::remove_var("REIN_HTTP_TOKEN");
            },
        }
    }

    #[tokio::test]
    #[serial_test::serial(rein_http_token_env)]
    async fn oauth_owner_cookie_is_secure_for_https_public_url() {
        let _guard = env_lock().lock().await;
        let original = std::env::var("REIN_HTTP_TOKEN").ok();
        unsafe {
            std::env::set_var("REIN_HTTP_TOKEN", "owner-secret");
        }
        let dir = tempdir().unwrap();
        let mut config = test_config(&dir.path().join("oauth-secure-cookie.db"));
        config.server.public_url = Some("https://rein.example.com".to_string());

        let session_ok = Request::builder()
            .method("POST")
            .uri("/api/session")
            .header("x-rein-action", "1")
            .header("authorization", "Bearer owner-secret")
            .body(())
            .unwrap();
        let response = handle_rest_request(&session_ok, &config).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let session_cookies: Vec<&str> = response
            .headers()
            .get_all(hyper::header::SET_COOKIE)
            .iter()
            .filter_map(|value| value.to_str().ok())
            .collect();
        assert!(
            session_cookies
                .iter()
                .any(|value| value.contains("rein_oauth_owner=owner-secret")
                    && value.contains("Path=/oauth/authorize")
                    && value.contains("Secure")),
            "OAuth owner cookie must be Secure when public_url uses HTTPS: {session_cookies:?}"
        );
        assert!(
            session_cookies
                .iter()
                .any(|value| value.contains("rein_http_token=owner-secret")
                    && value.contains("Path=/api")
                    && value.contains("Secure")),
            "API session cookie must be Secure when public_url uses HTTPS: {session_cookies:?}"
        );

        match original {
            Some(v) => unsafe {
                std::env::set_var("REIN_HTTP_TOKEN", v);
            },
            None => unsafe {
                std::env::remove_var("REIN_HTTP_TOKEN");
            },
        }
    }

    #[tokio::test]
    #[serial_test::serial(global_state)]
    async fn recall_stream_pages_results_without_changing_legacy_endpoint() {
        // Joins `global_state` so REIN_HTTP_TOKEN mutations from racing
        // auth tests can't make `require_read_token` reject these GETs
        // (which produces a 401 with no `count` field and panics the
        // assertion at "count == Some(2)").
        let _guard = env_lock().lock().await;
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("memories.db");
        let config = test_config(&db_path);
        let store = SqliteStore::new(&db_path, &config.embedding_model(), 3072).unwrap();
        let ids: Vec<String> = [
            ("alpha", "streaming alpha"),
            ("beta", "streaming beta"),
            ("gamma", "streaming gamma"),
        ]
        .into_iter()
        .map(|(summary, content)| store.store(test_memory(summary, summary, content)).unwrap())
        .collect();
        assert_eq!(ids.len(), 3);

        let page1 = Request::builder()
            .method("GET")
            .uri("/api/recall_stream?q=streaming&limit=2&offset=0")
            .body(())
            .unwrap();
        let response = handle_rest_request(&page1, &config).await.unwrap();
        let json = read_json(response).await;
        assert_eq!(json["count"].as_u64(), Some(2));
        assert_eq!(json["offset"].as_u64(), Some(0));
        assert_eq!(json["limit"].as_u64(), Some(2));
        assert_eq!(json["next_offset"].as_u64(), Some(2));
        assert_eq!(json["has_more"].as_bool(), Some(true));
        assert_eq!(json["results"].as_array().unwrap().len(), 2);

        let page2 = Request::builder()
            .method("GET")
            .uri("/api/recall_stream?q=streaming&limit=2&offset=2")
            .body(())
            .unwrap();
        let response = handle_rest_request(&page2, &config).await.unwrap();
        let json = read_json(response).await;
        assert_eq!(json["count"].as_u64(), Some(1));
        assert_eq!(json["offset"].as_u64(), Some(2));
        assert_eq!(json["limit"].as_u64(), Some(2));
        assert!(json["next_offset"].is_null());
        assert_eq!(json["has_more"].as_bool(), Some(false));
        assert_eq!(json["results"].as_array().unwrap().len(), 1);

        let legacy = Request::builder()
            .method("GET")
            .uri("/api/memories?q=streaming&limit=2")
            .body(())
            .unwrap();
        let response = handle_rest_request(&legacy, &config).await.unwrap();
        let json = read_json(response).await;
        assert_eq!(json["count"].as_u64(), Some(2));
        assert!(json.get("next_offset").is_none());
        assert_eq!(json["results"].as_array().unwrap().len(), 2);
    }

    /// v0.26 D direction (B_REST_MCP): `/api/adaptive` JSON response MUST
    /// include the `synthesis` key on a fresh DB (cold-start state). The GUI
    /// Adaptive page conditions its empty-state branch on the presence of
    /// this key — a regression here would silently break the synthesis
    /// observability surface even though the rest of `/api/adaptive` looks
    /// healthy.
    ///
    /// Cold-start contract per implementation-contract §4.3:
    ///     synthesis = { "by_cluster": [], "global": null }
    #[tokio::test]
    #[serial_test::serial(global_state)]
    async fn api_adaptive_response_includes_synthesis_cold_start_shape() {
        let _guard = env_lock().lock().await;
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("adaptive.db");
        let config = test_config(&db_path);
        // Touch the store so the schema migrations run before /api/adaptive
        // queries it. Without this, the inventory dispatcher would still
        // succeed (adaptive_status uses unwrap_or_default on missing rows)
        // but the test would also exercise the lazy-init path — keeping it
        // explicit makes the cold-start contract unambiguous.
        let _store = SqliteStore::new(&db_path, &config.embedding_model(), 3072).unwrap();

        let req = Request::builder()
            .method("GET")
            .uri("/api/adaptive")
            .body(())
            .unwrap();
        let response = handle_rest_request(&req, &config).await.unwrap();
        let json = read_json(response).await;

        // Existing keys preserved (smoke-check that we didn't accidentally
        // restructure the response body) — at least one well-known field
        // from the pre-v0.26 shape MUST still be present.
        assert!(
            json.get("learned_alphas").is_some(),
            "/api/adaptive must keep its pre-v0.26 keys (learned_alphas)"
        );
        assert!(
            json.get("cluster_info").is_some(),
            "/api/adaptive must keep its pre-v0.26 keys (cluster_info)"
        );

        // v0.26 surface: `synthesis` key with cold-start contract shape.
        let synthesis = json
            .get("synthesis")
            .expect("/api/adaptive response must include `synthesis` key");
        assert_eq!(
            synthesis,
            &serde_json::json!({
                "by_cluster": [],
                "global": null,
            }),
            "cold-start synthesis projection must match contract §4.3 exactly"
        );
    }

    #[tokio::test]
    #[serial_test::serial(global_state)]
    async fn judge_calibration_projection_is_consistent_across_rest_and_adaptive_status() {
        let _guard = env_lock().lock().await;
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("judge-observability.db");
        let mut config = test_config(&db_path);
        config.ars.llm_judge.enabled = true;
        config.ars.llm_judge.synthesis_enabled = true;
        config.ars.llm_judge.concept_summary_enabled = true;
        config.ars.llm_judge.structural_anchors.mode =
            crate::config::JudgeStructuralAnchorMode::Enforce;
        config.llm.provider = "omlx".to_string();
        config.llm.omlx.model = Some("judge-observability-model".to_string());
        let _store = SqliteStore::new(&db_path, &config.embedding_model(), 3072).unwrap();

        let calibration_request = Request::builder()
            .method("GET")
            .uri("/api/judge/calibration")
            .body(())
            .unwrap();
        let calibration_response = handle_rest_request(&calibration_request, &config)
            .await
            .unwrap();
        let calibration_json = read_json(calibration_response).await;
        let rest_projection = &calibration_json["observability"];
        assert_eq!(rest_projection["synthesis"]["human"]["pair_count"], 0);
        assert!(rest_projection["synthesis"]["human"].get("kappa").is_none());
        assert_eq!(
            rest_projection["synthesis"]["structural"]["load_status"],
            "missing"
        );
        assert_eq!(
            rest_projection["synthesis"]["structural"]["status"],
            "unknown"
        );
        assert_eq!(
            rest_projection["synthesis"]["structural"]["basis"],
            "untrusted"
        );
        assert_eq!(
            rest_projection["synthesis"]["structural"]["requested_action"],
            "keep_configured_baseline"
        );
        assert_eq!(
            rest_projection["synthesis"]["structural"]["baseline_allowed"],
            false
        );
        assert!(rest_projection["synthesis"]["structural"]
            .get("action_allowed")
            .is_none());
        assert!(rest_projection["synthesis"]["structural"]
            .get("blocks_release")
            .is_none());
        assert_eq!(
            rest_projection["synthesis"]["structural"]["recall_fusion_promotion"]
                ["requested_action"],
            "promote_recall_fusion"
        );
        assert_eq!(
            rest_projection["synthesis"]["structural"]["recall_fusion_promotion"]
                ["release_blocked"],
            true
        );
        assert_eq!(
            rest_projection["synthesis"]["structural"]["configured_baseline_scale"],
            0.0
        );

        let adaptive_request = Request::builder()
            .method("GET")
            .uri("/api/adaptive")
            .body(())
            .unwrap();
        let adaptive_response = handle_rest_request(&adaptive_request, &config)
            .await
            .unwrap();
        let adaptive_json = read_json(adaptive_response).await;
        assert_eq!(&adaptive_json["judge_calibration"], rest_projection);

        let trust_request = Request::builder()
            .method("GET")
            .uri("/api/trust-measurement")
            .body(())
            .unwrap();
        let trust_response = handle_rest_request(&trust_request, &config).await.unwrap();
        let trust_json = read_json(trust_response).await;
        assert_eq!(&trust_json["judge_calibration"], rest_projection);
        assert_eq!(
            trust_json["recall_fusion_calibration"],
            adaptive_json["recall_fusion_calibration"]
        );
    }

    #[tokio::test]
    #[serial_test::serial(global_state)]
    async fn artifacts_endpoints_expose_proxy_artifacts_with_transcript() {
        // Joins the global_state serial group so it can't race tests that mutate
        // REIN_HTTP_TOKEN (api_artifacts_auth_gate_matrix and friends).  When
        // REIN_HTTP_TOKEN was set by a racing test, require_read_token would
        // reject this GET with 401 and the `artifacts` field would be missing,
        // producing a bare `Option::unwrap()` panic at line 1473.
        let _guard = env_lock().lock().await;
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("artifacts.db");
        let config = test_config(&db_path);
        let store = SqliteStore::new(&db_path, &config.embedding_model(), 3072).unwrap();

        let artifact_id = store
            .store_session_artifact(SessionArtifact {
                id: String::new(),
                schema_version: 1,
                artifact_kind: "proxy_first_party_ws".to_string(),
                session_id: Some("thread_123".to_string()),
                title: Some("WS GET /responses".to_string()),
                summary: Some("codex-first-party websocket mirror".to_string()),
                source_agent: Some("proxy".to_string()),
                source_label: Some("proxy:codex-first-party-ws".to_string()),
                is_subagent: false,
                started_at: None,
                ended_at: None,
                turn_count: 3,
                transcript_text: "authorization: <redacted>\nchatgpt-account-id: <redacted>\nresponse.output_text.delta\nhello ws".to_string(),
                transcript_json: Some(
                    r#"{"authorization":"<redacted>","chatgpt_account_id":"<redacted>","event":"response.output_text.delta"}"#.to_string(),
                ),
                episode_id: None,
                created_at: Utc::now(),
            })
            .unwrap();

        let list = Request::builder()
            .method("GET")
            .uri("/api/artifacts?limit=10&offset=0")
            .body(())
            .unwrap();
        let response = handle_rest_request(&list, &config).await.unwrap();
        let json = read_json(response).await;
        let artifacts = json["artifacts"].as_array().unwrap();
        assert_eq!(artifacts.len(), 1);
        assert_eq!(artifacts[0]["id"].as_str(), Some(artifact_id.as_str()));
        assert_eq!(
            artifacts[0]["artifact_kind"].as_str(),
            Some("proxy_first_party_ws")
        );
        assert_eq!(
            artifacts[0]["source_label"].as_str(),
            Some("proxy:codex-first-party-ws")
        );

        let detail = Request::builder()
            .method("GET")
            .uri(format!(
                "/api/artifacts/{}?include_transcript=true",
                artifact_id
            ))
            .body(())
            .unwrap();
        let response = handle_rest_request(&detail, &config).await.unwrap();
        let json = read_json(response).await;
        assert_eq!(json["id"].as_str(), Some(artifact_id.as_str()));
        assert_eq!(json["artifact_kind"].as_str(), Some("proxy_first_party_ws"));
        assert_eq!(json["session_id"].as_str(), Some("thread_123"));
        assert!(json["episode_id"].is_null());
        assert_eq!(json["transcript_available"].as_bool(), Some(true));
        assert!(json["transcript_text"]
            .as_str()
            .unwrap()
            .contains("response.output_text.delta"));
        assert!(json["transcript_text"]
            .as_str()
            .unwrap()
            .contains("<redacted>"));
        assert!(!json["transcript_text"]
            .as_str()
            .unwrap()
            .contains("Bearer "));
        assert!(json["transcript_json"]
            .as_str()
            .unwrap()
            .contains("<redacted>"));
    }

    // --- New tests: Stream B fixes (C3 auth, R2 raw-token redaction, H6 size cap, M4 gating) ---

    fn insert_artifact(store: &SqliteStore, text: &str, json_raw: Option<String>) -> String {
        store
            .store_session_artifact(SessionArtifact {
                id: String::new(),
                schema_version: 1,
                artifact_kind: "proxy_first_party_ws".to_string(),
                session_id: Some("thread_test".to_string()),
                title: None,
                summary: None,
                source_agent: Some("proxy".to_string()),
                source_label: Some("proxy:test".to_string()),
                is_subagent: false,
                started_at: None,
                ended_at: None,
                turn_count: 0,
                transcript_text: text.to_string(),
                transcript_json: json_raw,
                episode_id: None,
                created_at: Utc::now(),
            })
            .unwrap()
    }

    // Serialize env-var tests so parallel cases don't race on REIN_HTTP_TOKEN.
    // Async mutex so the guard is Send across `.await` (no `await_holding_lock`).
    fn env_lock() -> &'static tokio::sync::Mutex<()> {
        static LOCK: std::sync::OnceLock<tokio::sync::Mutex<()>> = std::sync::OnceLock::new();
        LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
    }

    #[tokio::test]
    #[serial_test::serial(global_state)]
    async fn api_artifacts_reports_page_metadata_for_offset_limit_clients() {
        let _guard = env_lock().lock().await;
        std::env::remove_var("REIN_HTTP_TOKEN");
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("artifacts.db");
        let config = test_config(&db_path);
        let store = SqliteStore::new(&db_path, &config.embedding_model(), 3072).unwrap();
        insert_artifact(&store, "artifact one", None);
        insert_artifact(&store, "artifact two", None);
        insert_artifact(&store, "artifact three", None);
        drop(store);

        let page1 = Request::builder()
            .method("GET")
            .uri("/api/artifacts?limit=2&offset=0")
            .body(())
            .unwrap();
        let response = handle_rest_request(&page1, &config).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let json = read_json(response).await;
        assert_eq!(json["artifacts"].as_array().unwrap().len(), 2);
        assert_eq!(json["count"].as_u64(), Some(2));
        assert_eq!(json["offset"].as_u64(), Some(0));
        assert_eq!(json["limit"].as_u64(), Some(2));
        assert_eq!(json["next_offset"].as_u64(), Some(2));
        assert_eq!(json["has_more"].as_bool(), Some(true));

        let page2 = Request::builder()
            .method("GET")
            .uri("/api/artifacts?limit=2&offset=2")
            .body(())
            .unwrap();
        let response = handle_rest_request(&page2, &config).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let json = read_json(response).await;
        assert_eq!(json["artifacts"].as_array().unwrap().len(), 1);
        assert_eq!(json["count"].as_u64(), Some(1));
        assert_eq!(json["offset"].as_u64(), Some(2));
        assert_eq!(json["limit"].as_u64(), Some(2));
        assert!(json["next_offset"].is_null());
        assert_eq!(json["has_more"].as_bool(), Some(false));
    }

    struct EnvVarGuard {
        key: &'static str,
        original: Option<std::ffi::OsString>,
    }

    impl EnvVarGuard {
        fn set_path(key: &'static str, value: &std::path::Path) -> Self {
            let original = std::env::var_os(key);
            unsafe {
                std::env::set_var(key, value);
            }
            Self { key, original }
        }
    }

    impl Drop for EnvVarGuard {
        fn drop(&mut self) {
            match &self.original {
                Some(value) => unsafe {
                    std::env::set_var(self.key, value);
                },
                None => unsafe {
                    std::env::remove_var(self.key);
                },
            }
        }
    }

    struct CurrentDirGuard {
        original: std::path::PathBuf,
    }

    impl CurrentDirGuard {
        fn change_to(path: &std::path::Path) -> Self {
            let original = std::env::current_dir().unwrap();
            std::env::set_current_dir(path).unwrap();
            Self { original }
        }
    }

    impl Drop for CurrentDirGuard {
        fn drop(&mut self) {
            std::env::set_current_dir(&self.original).unwrap();
        }
    }

    #[test]
    #[serial_test::serial(global_state)]
    fn recall_synthesis_adaptive_state_uses_resolved_auto_path() {
        let dir = tempdir().unwrap();
        let _home = EnvVarGuard::set_path("HOME", dir.path());

        let mut config = ReinConfig::default();
        config.database.path = "auto".to_string();
        config.embedding.provider = "none".to_string();
        config.query_expansion.provider = "none".to_string();
        config.sync.supermemory_enabled = false;
        config.sync.auto_memory_enabled = false;

        let resolved_db = config.resolve_db_path();
        assert_ne!(
            resolved_db,
            std::path::PathBuf::from("auto"),
            "test must exercise the auto sentinel rather than a literal path"
        );
        let store = SqliteStore::new(&resolved_db, &config.embedding_model(), 3072).unwrap();

        let query = "connection pool";
        let query_type = crate::search::classify::classify(query, false, false)
            .query_type
            .synthesis_bucket_label()
            .to_string();
        let mut by_cluster = std::collections::HashMap::new();
        by_cluster.insert(
            crate::store::adaptive::synthesis_bucket_key(Some(42), &query_type),
            crate::store::adaptive::ClusterSynthesisStats {
                viewed_count: 1,
                useful_rate: 0.0,
                ..Default::default()
            },
        );
        let state = crate::store::adaptive::AdaptiveState {
            synthesis_feedback_stats: Some(crate::store::adaptive::SynthesisFeedbackState {
                by_cluster,
                ..Default::default()
            }),
            ..Default::default()
        };
        state.save_snapshot(store.conn()).unwrap();
        drop(store);

        let (loaded, runtime_adoption_weight) = {
            let _cwd = CurrentDirGuard::change_to(dir.path());
            recall_synthesis_adaptive_state(&config)
        };
        let loaded = loaded.expect("adaptive state must load from the resolved auto DB");
        assert!(
            runtime_adoption_weight.synthesis_gate <= f64::EPSILON
                && runtime_adoption_weight.judge_sample_rate <= f64::EPSILON
                && runtime_adoption_weight.llm_feedback_decay <= f64::EPSILON,
            "fresh test DB has no ARS parameter policy and must fail closed"
        );
        let loaded_synthesis = loaded
            .synthesis_feedback_stats
            .expect("saved synthesis feedback state");
        assert!(
            loaded_synthesis.by_cluster.contains_key(
                &crate::store::adaptive::synthesis_bucket_key(Some(42), &query_type)
            ),
            "REST synthesis adaptive helper must not open a literal `auto` DB"
        );
        assert!(
            !dir.path().join("auto").exists(),
            "resolved auto helper must not create/read a literal `auto` DB"
        );
    }

    #[tokio::test]
    #[serial_test::serial(global_state)]
    async fn api_artifacts_auth_gate_matrix() {
        let _guard = env_lock().lock().await;

        // Case 1: REIN_HTTP_TOKEN unset ⇒ permissive (dev convenience).
        std::env::remove_var("REIN_HTTP_TOKEN");
        let dir1 = tempdir().unwrap();
        let db_path1 = dir1.path().join("a1.db");
        let config1 = test_config(&db_path1);
        let _s1 = SqliteStore::new(&db_path1, &config1.embedding_model(), 3072).unwrap();
        let req = Request::builder()
            .method("GET")
            .uri("/api/artifacts")
            .body(())
            .unwrap();
        assert_eq!(
            handle_rest_request(&req, &config1).await.unwrap().status(),
            StatusCode::OK
        );

        // Case 2: token set, request without header → 401.
        std::env::set_var("REIN_HTTP_TOKEN", "secret-token-xyz");
        let dir2 = tempdir().unwrap();
        let db_path2 = dir2.path().join("a2.db");
        let config2 = test_config(&db_path2);
        let _s2 = SqliteStore::new(&db_path2, &config2.embedding_model(), 3072).unwrap();
        let req_no_token = Request::builder()
            .method("GET")
            .uri("/api/artifacts")
            .body(())
            .unwrap();
        assert_eq!(
            handle_rest_request(&req_no_token, &config2)
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED
        );

        // Case 3: wrong token → 401.
        let req_wrong = Request::builder()
            .method("GET")
            .uri("/api/artifacts")
            .header("x-rein-token", "wrong")
            .body(())
            .unwrap();
        assert_eq!(
            handle_rest_request(&req_wrong, &config2)
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED
        );

        // Case 4: correct token → 200.
        let req_ok = Request::builder()
            .method("GET")
            .uri("/api/artifacts")
            .header("x-rein-token", "secret-token-xyz")
            .body(())
            .unwrap();
        assert_eq!(
            handle_rest_request(&req_ok, &config2)
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );

        let req_bearer = Request::builder()
            .method("GET")
            .uri("/api/artifacts")
            .header("authorization", "Bearer secret-token-xyz")
            .body(())
            .unwrap();
        assert_eq!(
            handle_rest_request(&req_bearer, &config2)
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );

        let req_cookie = Request::builder()
            .method("GET")
            .uri("/api/artifacts")
            .header("cookie", "rein_http_token=secret-token-xyz")
            .body(())
            .unwrap();
        assert_eq!(
            handle_rest_request(&req_cookie, &config2)
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );

        std::env::remove_var("REIN_HTTP_TOKEN");
    }

    #[tokio::test]
    async fn memoir_inspect_missing_concept_returns_404() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("memoir-inspect.db");
        let config = test_config(&db_path);
        let _store = SqliteStore::new(&db_path, &config.embedding_model(), 3072).unwrap();

        let req = Request::builder()
            .method("GET")
            .uri("/api/memoirs/missing/inspect/concept")
            .body(())
            .unwrap();
        let response = handle_rest_request(&req, &config).await.unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    #[serial_test::serial(global_state)]
    async fn api_artifact_detail_redacts_raw_bearer_tokens() {
        let _guard = env_lock().lock().await;
        std::env::remove_var("REIN_HTTP_TOKEN");
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("artifacts.db");
        let config = test_config(&db_path);
        let store = SqliteStore::new(&db_path, &config.embedding_model(), 3072).unwrap();

        // Raw unredacted Bearer token in transcript — the endpoint MUST redact it.
        let raw =
            "POST /responses\nAuthorization: Bearer sk-secret-raw-abc123xyz456\nContent-Type: application/json";
        let id = insert_artifact(&store, raw, None);

        let req = Request::builder()
            .method("GET")
            .uri(format!("/api/artifacts/{}?include_transcript=true", id))
            .body(())
            .unwrap();
        let response = handle_rest_request(&req, &config).await.unwrap();
        let json = read_json(response).await;
        let text = json["transcript_text"].as_str().unwrap();
        assert!(
            !text.contains("sk-secret-raw-abc123xyz456"),
            "raw bearer token must be redacted"
        );
    }

    #[tokio::test]
    #[serial_test::serial(global_state)]
    async fn api_artifact_detail_omits_transcripts_when_include_false() {
        let _guard = env_lock().lock().await;
        std::env::remove_var("REIN_HTTP_TOKEN");
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("artifacts.db");
        let config = test_config(&db_path);
        let store = SqliteStore::new(&db_path, &config.embedding_model(), 3072).unwrap();

        let id = insert_artifact(
            &store,
            "Authorization: Bearer sk-test-token-abcdef123456\nbody",
            Some(r#"{"secret":"sk-test-token-abcdef123456"}"#.to_string()),
        );

        // Default (no include_transcript=true) → both transcript fields omitted.
        let req = Request::builder()
            .method("GET")
            .uri(format!("/api/artifacts/{}", id))
            .body(())
            .unwrap();
        let response = handle_rest_request(&req, &config).await.unwrap();
        let json = read_json(response).await;
        assert!(
            json["transcript_text"].is_null(),
            "transcript_text must be null when include_transcript=false"
        );
        assert!(
            json["transcript_json"].is_null(),
            "transcript_json must be null when include_transcript=false"
        );
        // transcript_available is still reported so the GUI can show a button.
        assert_eq!(json["transcript_available"].as_bool(), Some(true));
    }

    #[tokio::test]
    #[serial_test::serial(global_state)]
    async fn api_artifact_detail_truncates_oversize_body() {
        let _guard = env_lock().lock().await;
        std::env::remove_var("REIN_HTTP_TOKEN");
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("artifacts.db");
        let config = test_config(&db_path);
        let store = SqliteStore::new(&db_path, &config.embedding_model(), 3072).unwrap();

        // 3 MiB body exceeds the 2 MiB cap.
        let big = "x".repeat(MAX_ARTIFACT_RESPONSE_BYTES + 1024 * 1024);
        let id = insert_artifact(&store, &big, None);

        let req = Request::builder()
            .method("GET")
            .uri(format!("/api/artifacts/{}?include_transcript=true", id))
            .body(())
            .unwrap();
        let response = handle_rest_request(&req, &config).await.unwrap();
        let json = read_json(response).await;
        assert_eq!(json["transcript_truncated"].as_bool(), Some(true));
        let returned = json["transcript_text"].as_str().unwrap();
        assert!(
            returned.len() <= MAX_ARTIFACT_RESPONSE_BYTES,
            "returned body must be <= cap, got {}",
            returned.len()
        );
    }

    #[tokio::test]
    async fn store_failure_answers_with_a_generic_internal_error() {
        // A database path below a regular file can never be opened; the
        // resulting error text names that path.
        let dir = tempdir().unwrap();
        let blocker = dir.path().join("blocker-file");
        std::fs::write(&blocker, b"not a directory").unwrap();
        let config = test_config(&blocker.join("memories.db"));

        let response = api_episodes(&config, &std::collections::HashMap::new());

        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let json = read_json(response).await;
        assert_eq!(json["error"].as_str(), Some(INTERNAL_ERROR_MESSAGE));
        assert!(!json.to_string().contains("blocker-file"), "{json}");

        // The same rule holds for errors that carry their own status.
        let response = kinded_error_response(
            "test",
            StatusCode::INTERNAL_SERVER_ERROR,
            &"no such table: memories",
        );
        let json = read_json(response).await;
        assert_eq!(json["error"].as_str(), Some(INTERNAL_ERROR_MESSAGE));
        let response =
            kinded_error_response("test", StatusCode::NOT_FOUND, &"memoir 'x' not found");
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        let json = read_json(response).await;
        assert_eq!(json["error"].as_str(), Some("memoir 'x' not found"));
    }

    #[tokio::test]
    #[serial_test::serial(global_state)]
    async fn op_route_store_failure_answers_with_a_generic_internal_error() {
        let _guard = env_lock().lock().await;
        std::env::remove_var("REIN_HTTP_TOKEN");
        // `/api/stats` is served by the op dispatcher and opens the store,
        // which cannot exist below a regular file.
        let dir = tempdir().unwrap();
        let blocker = dir.path().join("blocker-file");
        std::fs::write(&blocker, b"not a directory").unwrap();
        let config = test_config(&blocker.join("memories.db"));

        let req = Request::builder()
            .method("GET")
            .uri("/api/stats")
            .body(())
            .unwrap();
        let response = handle_rest_request(&req, &config).await.unwrap();

        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let json = read_json(response).await;
        assert_eq!(json["error"].as_str(), Some(INTERNAL_ERROR_MESSAGE));
    }

    // ---- Phase 2.2 H3/H5 real-consumer parity matrix ----
    //
    // Exercises the full auth + body-JSON decode path for the two ops
    // migrated in the session batch (rein_ingest_session and doctor_fix).
    // Earlier phases proved the framework via unit tests on
    // `enforce_auth_policy`; these are the first E2E checks asserting the
    // declared `auth = "mutation_marker"` actually rejects forbidden
    // requests at the inventory dispatch layer and the H5 JSON body is
    // decoded (not the empty query string) for POSTs.

    fn build_post(uri: &str, with_action: bool, body: &[u8]) -> Request<()> {
        let mut b = Request::builder()
            .method(Method::POST)
            .uri(uri)
            .header("content-type", "application/json");
        if with_action {
            b = b.header("x-rein-action", "1");
        }
        // The handle_rest_request_with_body contract ignores req body type
        // (body bytes come through the `body` argument), so `()` is fine.
        let _ = body; // bytes are passed separately; silence warning.
        b.body(()).unwrap()
    }

    #[tokio::test]
    async fn ingest_session_rejects_missing_mutation_marker() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("memories.db");
        let config = test_config(&db_path);
        let body = Bytes::from(r#"{"content":"hello"}"#);
        let req = build_post("/api/ingest_session", false, &body);
        let resp = handle_rest_request_with_body(&req, Some(body), &config)
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn ingest_session_rejects_malformed_json_body() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("memories.db");
        let config = test_config(&db_path);
        // Missing closing brace → serde_json reports parse error → 400
        // via the macro's `.with_kind(OpsErrorKind::BadRequest)` mapping.
        let body = Bytes::from(r#"{"content":"hello"#);
        let req = build_post("/api/ingest_session", true, &body);
        let resp = handle_rest_request_with_body(&req, Some(body), &config)
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn ingest_session_rejects_empty_payload_params() {
        // Payload has neither `content` nor `turns` — the op itself tags
        // this BadRequest, going through the same H4 kind-plumbing path as
        // macro-emitted parse errors. Distinct code path from JSON malform.
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("memories.db");
        let config = test_config(&db_path);
        let body = Bytes::from(r#"{}"#);
        let req = build_post("/api/ingest_session", true, &body);
        let resp = handle_rest_request_with_body(&req, Some(body), &config)
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let json = read_json(resp).await;
        assert!(
            json["error"].as_str().unwrap_or("").contains("content"),
            "error should mention missing content/turns: {}",
            json,
        );
    }

    #[tokio::test]
    #[serial_test::serial(global_state)]
    async fn ingest_session_accepts_valid_content_body() {
        // Lightweight success: a 20-char payload is well under the 500 KB
        // ceiling. Joins `global_state` since extraction may touch shared
        // caches in parallel with other artifact tests.
        let _guard = env_lock().lock().await;
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("memories.db");
        let config = test_config(&db_path);
        let body = Bytes::from(r#"{"content":"hello world from h5 parity test"}"#);
        let req = build_post("/api/ingest_session", true, &body);
        let resp = handle_rest_request_with_body(&req, Some(body), &config)
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "valid ingest body must return 200"
        );
        let json = read_json(resp).await;
        // Successful ingest always emits a queued flag; artifact_id and
        // episode_id may be null when extraction skips (e.g. short input).
        assert!(json.get("queued").is_some(), "missing queued: {}", json);
    }

    #[tokio::test]
    async fn doctor_fix_rejects_missing_mutation_marker() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("memories.db");
        let config = test_config(&db_path);
        let body = Bytes::from(r#"{}"#);
        let req = build_post("/api/doctor", false, &body);
        let resp = handle_rest_request_with_body(&req, Some(body), &config)
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn doctor_fix_rejects_malformed_body() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("memories.db");
        let config = test_config(&db_path);
        let body = Bytes::from(r#"{"network":"not-a-bool""#); // unterminated
        let req = build_post("/api/doctor", true, &body);
        let resp = handle_rest_request_with_body(&req, Some(body), &config)
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    #[serial_test::serial(global_state)]
    async fn doctor_fix_accepts_empty_object_body() {
        // Empty {} is the GUI's canonical POST body — all DoctorFixParams
        // fields default to false, fix is implied true in the op. Success
        // path returns a DoctorReport-shaped JSON.
        let _guard = env_lock().lock().await;
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("memories.db");
        let config = test_config(&db_path);
        let body = Bytes::from(r#"{}"#);
        let req = build_post("/api/doctor", true, &body);
        let resp = handle_rest_request_with_body(&req, Some(body), &config)
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let json = read_json(resp).await;
        // DoctorReport has a `checks` array; presence is enough to confirm
        // shape — we don't want to assert pass/fail because doctor runs
        // real diagnostics against the tempdir store.
        assert!(json.get("checks").is_some(), "missing checks: {}", json);
    }

    #[tokio::test]
    async fn handle_api_request_collects_body_and_dispatches() {
        // Full-path smoke: construct a real `Request<Full<Bytes>>` (the same
        // concrete body shape the hyper server receives) and route through
        // the body-aware entry point. Closes the gap between the ref-based
        // `handle_rest_request_with_body` tests (which pre-collect body) and
        // the production glue in server.rs that owns the body-read step.
        use http_body_util::Full;
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("memories.db");
        let config = test_config(&db_path);
        let body_bytes = Bytes::from(r#"{}"#);
        let req = Request::builder()
            .method(Method::POST)
            .uri("/api/doctor")
            .header("content-type", "application/json")
            .header("x-rein-action", "1")
            .body(Full::new(body_bytes))
            .unwrap();
        let resp = handle_api_request(req, &config).await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn handle_api_request_rejects_missing_action_header() {
        // Same as above but without `x-rein-action: 1` — full path still
        // rejects at the H3 enforcement layer, proving body isn't read before
        // auth (a subtle race would expose auth info via body-size checks).
        use http_body_util::Full;
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("memories.db");
        let config = test_config(&db_path);
        let req = Request::builder()
            .method(Method::POST)
            .uri("/api/doctor")
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(r#"{}"#)))
            .unwrap();
        let resp = handle_api_request(req, &config).await;
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn handle_api_request_auth_rejects_before_body_cap() {
        use http_body_util::Full;
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("memories.db");
        let config = test_config(&db_path);
        let req = Request::builder()
            .method(Method::POST)
            .uri("/api/doctor")
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(vec![b'a'; 2 * 1024 * 1024])))
            .unwrap();
        let resp = handle_api_request(req, &config).await;
        assert_eq!(
            resp.status(),
            StatusCode::FORBIDDEN,
            "auth rejection should happen before the body-size gate on protected POST routes",
        );
    }

    #[tokio::test]
    async fn handle_api_request_returns_404_for_unknown_route() {
        use http_body_util::Full;
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("memories.db");
        let config = test_config(&db_path);
        let req = Request::builder()
            .method(Method::GET)
            .uri("/api/does_not_exist")
            .body(Full::new(Bytes::new()))
            .unwrap();
        let resp = handle_api_request(req, &config).await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn collect_body_capped_rejects_oversize() {
        // Sanity-check the body-cap guard independently of any specific op.
        // Default cap is 1 MiB; construct a 2 MiB Full<Bytes> body and
        // confirm the capped reader rejects it with 413.
        use http_body_util::Full;
        let big = Full::new(Bytes::from(vec![b'a'; 2 * 1024 * 1024]));
        let result = collect_body_capped(big).await;
        let resp = result.expect_err("2 MiB body must exceed 1 MiB cap");
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }

    /// Streaming body with no advertised upper bound — simulates a chunked
    /// transfer where the client lies about (or doesn't declare) size.
    /// `poll_frame` yields one 200 KiB chunk at a time until aborted.
    struct StreamingBody {
        remaining_chunks: usize,
    }

    impl hyper::body::Body for StreamingBody {
        type Data = Bytes;
        type Error = std::convert::Infallible;

        fn poll_frame(
            mut self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Option<Result<hyper::body::Frame<Bytes>, Self::Error>>> {
            if self.remaining_chunks == 0 {
                std::task::Poll::Ready(None)
            } else {
                self.remaining_chunks -= 1;
                std::task::Poll::Ready(Some(Ok(hyper::body::Frame::data(Bytes::from(
                    vec![b'x'; 200 * 1024],
                )))))
            }
        }

        fn size_hint(&self) -> hyper::body::SizeHint {
            // Deliberately claim no upper bound — this is the pre-fix
            // pathological case where collect_body_capped's old
            // `.collect().await + post-len-check` would buffer everything
            // before tripping the cap.
            hyper::body::SizeHint::new()
        }
    }

    #[test]
    fn initial_body_capacity_does_not_trust_a_large_advertised_length() {
        assert_eq!(initial_body_capacity(0, 1 << 20), 0);
        assert_eq!(initial_body_capacity(512, 1 << 20), 512);
        assert_eq!(initial_body_capacity(900 * 1024, 1 << 20), 64 * 1024);
        assert_eq!(initial_body_capacity(u64::MAX, 1 << 20), 64 * 1024);
        assert_eq!(initial_body_capacity(900 * 1024, 1000), 1000);
    }

    #[tokio::test]
    async fn a_body_larger_than_the_initial_reservation_is_collected_whole() {
        let payload = vec![b'y'; 300 * 1024];
        let body = http_body_util::Full::new(Bytes::from(payload.clone()));
        let collected = collect_body_capped(body).await.expect("under the cap");
        assert_eq!(collected.as_ref(), payload.as_slice());
    }

    #[tokio::test]
    async fn collect_body_capped_progressive_on_streaming_body() {
        // 6 chunks of 200 KiB = 1200 KiB, above the 1 MiB default cap.
        // With the progressive frame-loop, cap fires mid-stream; with the
        // old implementation this test was the missing regression signal.
        let body = StreamingBody {
            remaining_chunks: 6,
        };
        let result = collect_body_capped(body).await;
        let resp = result.expect_err("streaming body past cap must 413");
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }

    #[tokio::test]
    async fn a_body_that_does_not_arrive_in_time_is_answered_408() {
        /// One chunk, then nothing, and never an end.
        struct Stalled(bool);
        impl hyper::body::Body for Stalled {
            type Data = Bytes;
            type Error = std::convert::Infallible;
            fn poll_frame(
                mut self: std::pin::Pin<&mut Self>,
                _cx: &mut std::task::Context<'_>,
            ) -> std::task::Poll<Option<Result<hyper::body::Frame<Bytes>, Self::Error>>>
            {
                if std::mem::replace(&mut self.0, true) {
                    return std::task::Poll::Pending;
                }
                std::task::Poll::Ready(Some(Ok(hyper::body::Frame::data(Bytes::from_static(
                    b"{\"half\":",
                )))))
            }
        }
        let answered = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            collect_body_capped_within(Stalled(false), std::time::Duration::from_millis(100)),
        )
        .await
        .expect("the read gives up on its own");
        let response = answered.expect_err("a body that never ends is no body");
        assert_eq!(response.status(), StatusCode::REQUEST_TIMEOUT);
    }

    #[tokio::test]
    async fn collect_body_capped_streaming_under_cap() {
        // 4 chunks of 200 KiB = 800 KiB, well under the 1 MiB cap.
        // Confirms the progressive loop drains the full stream and returns
        // the assembled buffer — not just the cap-rejection path.
        let body = StreamingBody {
            remaining_chunks: 4,
        };
        let result = collect_body_capped(body).await;
        let bytes = result.expect("streaming body under cap must succeed");
        assert_eq!(bytes.len(), 4 * 200 * 1024);
    }

    #[tokio::test]
    async fn doctor_fix_honors_explicit_fix_false() {
        // Pre-migration `POST /api/doctor?fix=false&network=1` ran the
        // diagnostic without applying repairs. Post-migration this lives
        // in the DoctorFixParams JSON body. Without the Option<bool>-ish
        // default, every POST would force fix=true and silently repair.
        // We can't easily assert "didn't repair" at this layer (the
        // doctor report doesn't tag fixes-applied), but we can confirm
        // the request goes through (200) with fix explicitly false.
        use http_body_util::Full;
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("memories.db");
        let config = test_config(&db_path);
        let body = Bytes::from(r#"{"fix":false,"network":false}"#);
        let req = Request::builder()
            .method(Method::POST)
            .uri("/api/doctor")
            .header("content-type", "application/json")
            .header("x-rein-action", "1")
            .body(Full::new(body))
            .unwrap();
        let resp = handle_api_request(req, &config).await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    // ---- Phase 2.3 M3: auth/body-cap regression matrix for new POST routes ----
    //
    // Phase 2.3 added six new POST REST routes to the inventory dispatcher.
    // All declare `auth = "mutation_marker"` and are gated by the shared
    // body-cap middleware. The two tests below form a table-driven matrix that
    // asserts both invariants hold for every route, so a future refactor that
    // accidentally bypasses H3 auth or the body-cap for a specific inventory
    // route is caught immediately.

    /// POST routes migrated to the #[op] inventory and declared with
    /// `auth = "mutation_marker"`. Phase 2.3 added the first six; Phase 2.4
    /// adds `/api/feedback` so the auth + body-cap matrix covers it too.
    const NEW_POST_ROUTES: &[&str] = &[
        "/api/gc",
        "/api/dedup",
        "/api/dedup_concepts",
        "/api/organize",
        "/api/consolidate",
        "/api/cleanup",
        "/api/feedback",
    ];

    #[tokio::test]
    async fn new_post_routes_reject_missing_mutation_marker() {
        // Mirrors `ingest_session_rejects_missing_mutation_marker`: build_post
        // with `with_action = false`, call handle_rest_request_with_body, expect 403.
        // Auth runs before body collection so body content is irrelevant here.
        for route in NEW_POST_ROUTES {
            let dir = tempdir().unwrap();
            let db_path = dir.path().join("memories.db");
            let config = test_config(&db_path);
            let body = Bytes::from(r#"{}"#);
            let req = build_post(route, false, &body);
            let resp = handle_rest_request_with_body(&req, Some(body), &config)
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::FORBIDDEN,
                "{route} should 403 without x-rein-action: 1"
            );
        }
    }

    #[tokio::test]
    async fn new_post_routes_reject_oversized_body() {
        // Mirror image of `handle_api_request_auth_rejects_before_body_cap`
        // (which proves missing marker → 403 even with a 2 MiB body). Here
        // the marker IS present so auth passes; the body-cap gate fires next
        // and must return 413. Uses handle_api_request (Full<Bytes>) so that
        // collect_body_capped is exercised — handle_rest_request_with_body
        // takes pre-collected bytes and would bypass the cap entirely.
        use http_body_util::Full;
        let oversized = vec![b'a'; 2 * 1024 * 1024];
        for route in NEW_POST_ROUTES {
            let dir = tempdir().unwrap();
            let db_path = dir.path().join("memories.db");
            let config = test_config(&db_path);
            let req = Request::builder()
                .method(Method::POST)
                .uri(*route)
                .header("content-type", "application/json")
                .header("x-rein-action", "1")
                .body(Full::new(Bytes::from(oversized.clone())))
                .unwrap();
            let resp = handle_api_request(req, &config).await;
            assert_eq!(
                resp.status(),
                StatusCode::PAYLOAD_TOO_LARGE,
                "{route} should 413 for oversized body"
            );
        }
    }

    // ---- Phase 2.4 F1: feedback-specific E2E REST tests ----
    //
    // The Phase 2.3 M3 matrix above now covers /api/feedback for auth-marker
    // and body-cap. This test exercises the semantic validation path
    // (empty memory_ids → OpsErrorKind::BadRequest → 400) through the full
    // handle_rest_request_with_body → inventory dispatch path so the
    // BadRequest mapping is verified end-to-end for this op.

    #[tokio::test]
    async fn feedback_empty_memory_ids_returns_400() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("memories.db");
        let config = test_config(&db_path);
        let body = Bytes::from(r#"{"memory_ids":[]}"#);
        let req = build_post("/api/feedback", true, &body);
        let resp = handle_rest_request_with_body(&req, Some(body), &config)
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "/api/feedback with empty memory_ids should 400"
        );
    }

    /// Regression: `/api/memories` and `/api/recall_stream` must expose the
    /// server-generated `request_id` so clients can correlate later
    /// `POST /api/feedback` calls back to the originating recall. Previously
    /// the REST endpoint called `recall_temporal` (no request_id) which
    /// broke the M1 feedback→replay chain for every non-MCP caller.
    #[tokio::test]
    #[serial_test::serial(global_state)]
    async fn recall_response_includes_request_id_and_matches_feedback_event() {
        let _guard = env_lock().lock().await;
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("memories.db");
        let config = test_config(&db_path);
        let store = SqliteStore::new(&db_path, &config.embedding_model(), 3072).unwrap();
        store
            .store(test_memory(
                "debug",
                "pool fix",
                "connection pool saturation",
            ))
            .unwrap();

        let req = Request::builder()
            .method("GET")
            .uri("/api/memories?q=connection+pool&limit=5")
            .body(())
            .unwrap();
        let resp = handle_rest_request(&req, &config).await.unwrap();
        let json = read_json(resp).await;
        let request_id = json["request_id"]
            .as_str()
            .expect("recall response must include request_id")
            .to_string();
        assert!(!request_id.is_empty());

        // Feedback event must have been written with the same request_id.
        let store = SqliteStore::new(&db_path, &config.embedding_model(), 3072).unwrap();
        let logged: String = store
            .conn()
            .query_row(
                "SELECT request_id FROM feedback_events \
                  WHERE event_type = 'recall_complete' \
                  ORDER BY id DESC LIMIT 1",
                [],
                |r| r.get(0),
            )
            .expect("recall_complete event");
        assert_eq!(logged, request_id, "REST must propagate its request_id");

        // Streaming endpoint has the same contract.
        let req = Request::builder()
            .method("GET")
            .uri("/api/recall_stream?q=connection+pool&limit=5&offset=0")
            .body(())
            .unwrap();
        let resp = handle_rest_request(&req, &config).await.unwrap();
        let json = read_json(resp).await;
        assert!(
            json["request_id"].as_str().is_some(),
            "stream response must include request_id: {}",
            json
        );
    }

    /// v0.26.2 fix (Bug #O3): `recall_result_to_json` previously dropped
    /// `archival_summary` because the function hand-serializes sibling
    /// fields, bypassing the struct's `#[serde(skip_serializing_if)]` for
    /// the field. The REST recall path is the surface the Neural Wiki GUI
    /// consumes; without this insert, cold-tier memories never surfaced
    /// their condensed archival summary even when Cap C populated the
    /// field upstream.
    #[test]
    fn recall_result_to_json_surfaces_archival_summary() {
        let mut memory = test_memory("m1", "topic", "content");
        memory.tier = MemoryTier::Cold;
        memory.archival_summary = Some("condensed summary".to_string());
        let result = crate::search::recall::RecallResult {
            memory,
            score: 0.42,
            confidence: 0.7,
            sources_hit: 1,
            evidence_count: 0,
            evidence_preview: vec![],
            archival_summary: Some("condensed summary".to_string()),
        };
        let json = recall_result_to_json(&result);
        assert_eq!(
            json.get("archival_summary").and_then(|v| v.as_str()),
            Some("condensed summary"),
            "archival_summary MUST appear on the wire so GUI Cap C surfaces work; got {json}"
        );
    }

    /// v0.26.2 R4 F2: `recall_result_to_json` OMITS the key when None,
    /// matching the `RecallResult` struct's
    /// `#[serde(skip_serializing_if = "Option::is_none")]` and the TS
    /// type `archival_summary?: string`. Earlier R1 fix emitted JSON
    /// null which would break clients that branch on property presence.
    #[test]
    fn recall_result_to_json_omits_archival_summary_when_none() {
        let result = crate::search::recall::RecallResult {
            memory: test_memory("m1", "topic", "content"),
            score: 0.42,
            confidence: 0.7,
            sources_hit: 1,
            evidence_count: 0,
            evidence_preview: vec![],
            archival_summary: None,
        };
        let json = recall_result_to_json(&result);
        assert!(
            json.get("archival_summary").is_none(),
            "archival_summary key MUST be omitted when None to match the \
             optional TS type contract; got {json}"
        );
    }
}
