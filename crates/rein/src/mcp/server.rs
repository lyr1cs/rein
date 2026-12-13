use rmcp::model::{ServerCapabilities, ServerInfo};
use rmcp::{ServerHandler, ServiceExt};

use crate::config::ReinConfig;
use crate::mcp::session_store::PersistentSessionStore;
use http_body_util::BodyExt;
use rmcp::transport::streamable_http_server::{
    session::local::LocalSessionManager, StreamableHttpServerConfig, StreamableHttpService,
};
use serde_json::Value;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

/// MCP server for rein memory system.
///
/// Creates a new SqliteStore (SQLite connection) per request instead of sharing
/// a single Mutex<SqliteStore>. This eliminates the Mutex bottleneck and enables
/// concurrent read operations. SQLite with WAL mode + FULL_MUTEX handles write
/// serialization internally.
///
/// Post-Phase-3: every MCP tool is served through `OpsMcpEntry` inventory. The
/// old `#[tool_router]` scaffolding, the `non_store_count` / nudge-banner
/// counter, and the `tool_router` fallback in `call_tool` have been removed.
pub struct ReinServer {
    config: ReinConfig,
}

impl std::fmt::Debug for ReinServer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReinServer")
            .field("compact", &self.config.server.compact)
            .finish_non_exhaustive()
    }
}

impl ReinServer {
    /// Create a new ReinServer.
    ///
    /// Stores the config so each request can open its own connection via
    /// `config.open_store()`, eliminating the Mutex bottleneck.
    pub fn new(config: ReinConfig) -> Self {
        crate::ops::inventory::ensure_unique_registrations();
        Self { config }
    }

    fn compact(&self) -> bool {
        self.config.server.compact
    }

    /// Dispatch an inventory-registered op by MCP tool name without requiring
    /// a `RequestContext`. Used by regression tests that cannot construct a
    /// full rmcp `RequestContext`.
    #[cfg(test)]
    pub async fn dispatch_inventory(
        &self,
        tool_name: &str,
        args: serde_json::Value,
    ) -> Option<Result<String, String>> {
        let entry =
            inventory::iter::<crate::ops::OpsMcpEntry>().find(|e| e.mcp_name == tool_name)?;
        let runtime = std::sync::Arc::new(crate::ops::OpsRuntime::for_mcp(std::sync::Arc::new(
            self.config.clone(),
        )));
        runtime.set_compact(self.compact());
        Some(
            invoke_with_arg_repair(entry, runtime, args)
                .await
                .map_err(|e| e.to_string()),
        )
    }
}

/// Invoke an inventory op with the client's arguments as sent. Only if the
/// op rejects the payload at deserialization are string-encoded (or
/// float-encoded) values for params the advertised schema declares as
/// array / object / boolean / number decoded, and the call retried once.
/// A payload the op accepts as sent is never rewritten, so ops whose custom
/// deserializers take alternative encodings (comma-separated topic lists)
/// keep their meaning. A repaired call logs one WARN naming the tool and
/// params: that line is the signal that a client encodes arguments wrongly.
async fn invoke_with_arg_repair(
    entry: &crate::ops::OpsMcpEntry,
    runtime: std::sync::Arc<crate::ops::OpsRuntime>,
    args: serde_json::Value,
) -> crate::types::ReinResult<String> {
    let first = (entry.invoke)(runtime.clone(), args.clone()).await;
    if !matches!(first, Err(crate::types::ReinError::Serialization(_))) {
        return first;
    }
    let schema: serde_json::Value = (entry.input_schema)().into();
    let mut repaired = args;
    let coerced = crate::ops::coerce_args(&schema, &mut repaired);
    if coerced.is_empty() {
        return first;
    }
    tracing::warn!(
        tool = entry.mcp_name,
        params = ?coerced,
        "mcp: op rejected the payload; decoded string- or float-encoded params against the advertised schema and retried"
    );
    (entry.invoke)(runtime, repaired).await
}

#[cfg(test)]
const HTTP_SESSION_COOKIE: &str = "rein_http_token";
const SEC_FETCH_SITE: &str = "sec-fetch-site";

type HttpBoxBody = http_body_util::combinators::BoxBody<bytes::Bytes, std::convert::Infallible>;

#[derive(Debug, Clone, PartialEq, Eq)]
struct HttpRequestHost {
    host: String,
    port: Option<u16>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum HttpGuardRejection {
    BadRequest(&'static str),
    Forbidden(&'static str),
}

impl HttpGuardRejection {
    fn status(&self) -> hyper::StatusCode {
        match self {
            Self::BadRequest(_) => hyper::StatusCode::BAD_REQUEST,
            Self::Forbidden(_) => hyper::StatusCode::FORBIDDEN,
        }
    }

    fn message(&self) -> &'static str {
        match self {
            Self::BadRequest(message) | Self::Forbidden(message) => message,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StartupAuthPolicyWarning {
    // v0.35 Phase 3: the LegacyLoopbackTokenWins variant was removed —
    // `[server].allow_unauthenticated_loopback` no longer exists at runtime,
    // so the only remaining mid-startup auth warning is the explicit-policy
    // mismatch case below.
    ExplicitTokenIgnored,
}

fn startup_auth_policy_warning(
    auth_token_configured: bool,
    config: &ReinConfig,
    auth_policy: crate::auth::AuthPolicy,
) -> Option<StartupAuthPolicyWarning> {
    if !auth_token_configured {
        return None;
    }
    // v0.35 Phase 3: the legacy auth.is_none() + allow_unauthenticated_loopback
    // branch was removed alongside the bool itself. By the time this runs the
    // policy has either been set explicitly or the load already failed.
    if config.server.auth.is_some()
        && !matches!(
            auth_policy,
            crate::auth::AuthPolicy::BearerRequired | crate::auth::AuthPolicy::OAuth
        )
    {
        return Some(StartupAuthPolicyWarning::ExplicitTokenIgnored);
    }
    None
}

fn plain_http_response(
    status: hyper::StatusCode,
    body: &'static str,
) -> hyper::Response<HttpBoxBody> {
    hyper::Response::builder()
        .status(status)
        .header(hyper::header::CONTENT_TYPE, "text/plain; charset=utf-8")
        .body(http_body_util::Full::new(bytes::Bytes::from_static(body.as_bytes())).boxed())
        .unwrap_or_else(|_| {
            hyper::Response::new(
                http_body_util::Full::new(bytes::Bytes::from_static(b"internal error")).boxed(),
            )
        })
}

/// JSON-RPC 2.0 error envelope for `/mcp` 4xx responses.
///
/// Anthropic's MCP client (and other spec-compliant clients) parse JSON-RPC
/// error envelopes; a plain-text 4xx surfaces in claude.ai's UI as a
/// generic "An unknown error occurred connecting to the MCP server" with
/// no actionable detail. This helper produces a body of the form
/// `{"jsonrpc":"2.0","id":<id>,"error":{"code":<code>,"message":"..."}}`
/// with `Content-Type: application/json` so the broker can surface the
/// rejection reason in its UI. `extra_headers` carries OAuth challenge
/// (`WWW-Authenticate`) or other rejection-specific headers.
fn mcp_jsonrpc_error_response(
    status: hyper::StatusCode,
    code: i32,
    message: &str,
    id: serde_json::Value,
    extra_headers: &[(&'static str, String)],
) -> hyper::Response<HttpBoxBody> {
    let body = serde_json::json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": code, "message": message },
    });
    let bytes = serde_json::to_vec(&body).unwrap_or_else(|_| {
        br#"{"jsonrpc":"2.0","id":null,"error":{"code":-32603,"message":"internal"}}"#.to_vec()
    });
    let mut builder = hyper::Response::builder()
        .status(status)
        .header(hyper::header::CONTENT_TYPE, "application/json")
        .header("x-source-code", crate::SOURCE_URL)
        .header("x-license", crate::LICENSE_SPDX);
    for (name, value) in extra_headers {
        builder = builder.header(*name, value.as_str());
    }
    builder
        .body(http_body_util::Full::new(bytes::Bytes::from(bytes)).boxed())
        .unwrap_or_else(|_| plain_http_response(status, "internal error"))
}

/// Extract the JSON-RPC `id` field from a request body so error envelopes
/// can echo it back per JSON-RPC 2.0. Returns `Null` when the body isn't
/// parseable or has no `id` (which the spec then requires for the error
/// envelope's `id` field).
fn extract_jsonrpc_id(body: &[u8]) -> serde_json::Value {
    serde_json::from_slice::<serde_json::Value>(body)
        .ok()
        .and_then(|v| v.get("id").cloned())
        .unwrap_or(serde_json::Value::Null)
}

fn json_http_response(
    status: hyper::StatusCode,
    body: serde_json::Value,
) -> hyper::Response<HttpBoxBody> {
    let bytes = serde_json::to_vec(&body).unwrap_or_else(|_| b"{\"error\":\"internal\"}".to_vec());
    hyper::Response::builder()
        .status(status)
        .header(hyper::header::CONTENT_TYPE, "application/json")
        .header("x-source-code", crate::SOURCE_URL)
        .header("x-license", crate::LICENSE_SPDX)
        .body(http_body_util::Full::new(bytes::Bytes::from(bytes)).boxed())
        .unwrap_or_else(|_| {
            hyper::Response::new(
                http_body_util::Full::new(bytes::Bytes::from_static(b"{\"error\":\"internal\"}"))
                    .boxed(),
            )
        })
}

fn oauth_http_response(resp: crate::auth::oauth::OAuthResponse) -> hyper::Response<HttpBoxBody> {
    let mut builder = hyper::Response::builder()
        .status(resp.status)
        .header(hyper::header::CONTENT_TYPE, resp.content_type)
        .header("x-source-code", crate::SOURCE_URL)
        .header("x-license", crate::LICENSE_SPDX);
    for (name, value) in resp.headers {
        builder = builder.header(name, value);
    }
    builder
        .body(http_body_util::Full::new(bytes::Bytes::from(resp.body)).boxed())
        .unwrap_or_else(|_| {
            hyper::Response::new(
                http_body_util::Full::new(bytes::Bytes::from_static(b"internal error")).boxed(),
            )
        })
}

fn oauth_unauthorized_response(
    headers: &hyper::HeaderMap,
    config: &ReinConfig,
    resource_path: &str,
) -> hyper::Response<HttpBoxBody> {
    let issuer = crate::auth::oauth::metadata::issuer_from_request(headers, config);
    let metadata_path = oauth_protected_resource_metadata_path(resource_path);
    let challenge = format!("Bearer resource_metadata=\"{issuer}{metadata_path}\"");
    hyper::Response::builder()
        .status(hyper::StatusCode::UNAUTHORIZED)
        .header(hyper::header::CONTENT_TYPE, "text/plain; charset=utf-8")
        .header(hyper::header::WWW_AUTHENTICATE, challenge)
        .header("x-source-code", crate::SOURCE_URL)
        .header("x-license", crate::LICENSE_SPDX)
        .body(http_body_util::Full::new(bytes::Bytes::from_static(b"Unauthorized")).boxed())
        .unwrap_or_else(|_| plain_http_response(hyper::StatusCode::UNAUTHORIZED, "Unauthorized"))
}

fn oauth_protected_resource_metadata_path(resource_path: &str) -> String {
    let resource_path = resource_path
        .split_once('?')
        .map(|(path, _)| path)
        .unwrap_or(resource_path);
    if resource_path.is_empty() || resource_path == "/" {
        "/.well-known/oauth-protected-resource".to_string()
    } else if resource_path.starts_with('/') {
        format!("/.well-known/oauth-protected-resource{resource_path}")
    } else {
        format!("/.well-known/oauth-protected-resource/{resource_path}")
    }
}

fn oauth_resource_path_from_metadata_path(path: &str) -> Option<&str> {
    const PREFIX: &str = "/.well-known/oauth-protected-resource";
    if path == PREFIX {
        Some("")
    } else {
        path.strip_prefix(PREFIX)
            .filter(|resource_path| resource_path.starts_with('/'))
    }
}

fn http_guard_response(rejection: HttpGuardRejection, path: &str) -> hyper::Response<HttpBoxBody> {
    if path.starts_with("/mcp") {
        // claude.ai's MCP client wraps everything in JSON-RPC envelopes, so
        // a plain-text 4xx surfaces as a generic "unknown error" with no
        // actionable detail. Wrap host-guard rejections so the broker can
        // show the operator the real reason (Host header / browser-origin
        // mismatch).
        let code = match rejection {
            HttpGuardRejection::BadRequest(_) => -32600, // JSON-RPC: Invalid Request
            HttpGuardRejection::Forbidden(_) => -32001, // implementation-defined: rejected pre-auth
        };
        mcp_jsonrpc_error_response(
            rejection.status(),
            code,
            rejection.message(),
            serde_json::Value::Null,
            &[],
        )
    } else {
        plain_http_response(rejection.status(), rejection.message())
    }
}

fn normalize_host_for_guard(host: &str) -> String {
    let trimmed = host.trim();
    let without_brackets = trimmed
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(trimmed);
    without_brackets.trim_end_matches('.').to_ascii_lowercase()
}

fn parse_http_authority(value: &str) -> Option<HttpRequestHost> {
    let value = value.trim();
    if value.is_empty() {
        return None;
    }
    let authority = hyper::http::uri::Authority::try_from(value).ok()?;
    Some(HttpRequestHost {
        host: normalize_host_for_guard(authority.host()),
        port: authority.port_u16(),
    })
}

fn parse_allowed_http_authority(value: &str) -> Option<HttpRequestHost> {
    parse_http_authority(value).or_else(|| {
        let host = normalize_host_for_guard(value);
        if host.is_empty() {
            None
        } else {
            Some(HttpRequestHost { host, port: None })
        }
    })
}

/// The host a request names: its `Host` header, or, when it has none, the
/// authority of its URI. An HTTP/2 request carries the host in the
/// `:authority` pseudo-header, which arrives as the URI's authority and
/// not as a `Host` header.
fn parse_http_request_host(
    headers: &hyper::HeaderMap,
    uri: &hyper::Uri,
) -> Result<HttpRequestHost, HttpGuardRejection> {
    let host = match headers.get(hyper::header::HOST) {
        Some(host) => host
            .to_str()
            .map_err(|_| HttpGuardRejection::BadRequest("invalid Host header"))?,
        None => uri
            .authority()
            .map(|authority| authority.as_str())
            .ok_or(HttpGuardRejection::BadRequest("missing Host header"))?,
    };
    parse_http_authority(host).ok_or(HttpGuardRejection::BadRequest("invalid Host header"))
}

fn is_specific_bind_host(host: &str) -> bool {
    !matches!(host, "" | "*" | "0.0.0.0" | "::")
}

/// v0.27.3 F5/C3 startup predicate: returns `true` when the bind host is a
/// wildcard (`0.0.0.0`, `::`, `*`, empty) AND no explicit allowlist is
/// configured. Centralized so the `run_http` startup-refusal and unit
/// tests share a single source of truth.
pub(crate) fn wildcard_bind_requires_allowlist(
    bind_host: &str,
    allowed_hosts: Option<&[String]>,
) -> bool {
    !is_specific_bind_host(bind_host) && allowed_hosts.is_none_or(|hosts| hosts.is_empty())
}

pub(crate) fn auth_policy_requires_wildcard_allowlist(policy: crate::auth::AuthPolicy) -> bool {
    matches!(
        policy,
        crate::auth::AuthPolicy::LoopbackOnly
            | crate::auth::AuthPolicy::OAuth
            | crate::auth::AuthPolicy::Public
    )
}

/// True when the in-process Host-header guard should run for this bind.
/// Specific binds (loopback or concrete LAN IPs) always enable the guard;
/// wildcard binds enable it only when an explicit `[server].allowed_hosts`
/// is set (v0.27.3 F5/C3 — startup refuses to come up without one for
/// wildcard listeners, so the guard is never silently disabled there).
fn http_host_guard_enabled(bind_host: &str, allowed_hosts: Option<&[String]>) -> bool {
    if allowed_hosts.is_some_and(|hosts| !hosts.is_empty()) {
        return true;
    }
    is_specific_bind_host(&normalize_host_for_guard(bind_host))
}

fn http_allowed_hosts(bind_host: &str, allowed_hosts: Option<&[String]>) -> Vec<String> {
    // v0.27.3 F5/C3: when the operator supplies an explicit allowlist,
    // honor it as-is (still keep loopback so curl/health-checks work).
    if let Some(extra) = allowed_hosts {
        if !extra.is_empty() {
            let mut allowed = vec![
                "localhost".to_string(),
                "127.0.0.1".to_string(),
                "::1".to_string(),
            ];
            for host in extra {
                let trimmed = host.trim();
                if trimmed.is_empty() {
                    continue;
                }
                allowed.push(trimmed.to_string());
            }
            return allowed;
        }
    }

    let mut allowed = vec![
        "localhost".to_string(),
        "127.0.0.1".to_string(),
        "::1".to_string(),
    ];
    let normalized_bind = normalize_host_for_guard(bind_host);
    if is_specific_bind_host(&normalized_bind)
        && !allowed
            .iter()
            .any(|host| normalize_host_for_guard(host) == normalized_bind)
    {
        allowed.push(bind_host.trim().to_string());
    }
    allowed
}

fn http_host_is_allowed(
    host: &HttpRequestHost,
    bind_host: &str,
    allowed_hosts: Option<&[String]>,
) -> bool {
    http_allowed_hosts(bind_host, allowed_hosts)
        .iter()
        .filter_map(|allowed| parse_allowed_http_authority(allowed))
        .any(|allowed| {
            allowed.host == host.host
                && match allowed.port {
                    Some(port) => host.port == Some(port),
                    None => true,
                }
        })
}

fn validate_http_request_host(
    headers: &hyper::HeaderMap,
    uri: &hyper::Uri,
    bind_host: &str,
    allowed_hosts: Option<&[String]>,
) -> Result<HttpRequestHost, HttpGuardRejection> {
    let host = parse_http_request_host(headers, uri)?;
    if !http_host_is_allowed(&host, bind_host, allowed_hosts) {
        return Err(HttpGuardRejection::Forbidden("Host header is not allowed"));
    }
    Ok(host)
}

pub(super) fn is_mutating_http_surface_request(method: &hyper::Method, path: &str) -> bool {
    matches!(
        *method,
        hyper::Method::POST | hyper::Method::PUT | hyper::Method::PATCH | hyper::Method::DELETE
    ) && (path.starts_with("/api/") || path.starts_with("/mcp"))
}

/// v1.0: `/v1/*` is a versioned alias for the REST surface served under
/// `/api/*`. Rewrite the request URI in place at ingress so every downstream
/// guard (host / browser-mutation / auth) and dispatcher sees the canonical
/// `/api` path — no other call site needs to know about `/v1`. The query string
/// is preserved. No-op for non-`/v1/` paths (and for a bare `/v1`, which has no
/// resource and falls through like `/api`).
///
/// AUTH NOTE: `/v1` is the programmatic surface — authenticate with a header
/// token (`Authorization: Bearer <REIN_HTTP_TOKEN>` or `x-rein-token`), which is
/// path-independent. The browser session cookie (`rein_http_token`) is
/// deliberately scoped to `Path=/api` (see `session_cookie_value`), so cookie /
/// GUI auth uses `/api`, not `/v1`.
pub(super) fn normalize_versioned_api_path<B>(req: &mut hyper::Request<B>) {
    let Some(target) = req.uri().path().strip_prefix("/v1/").map(|rest| {
        let query = req
            .uri()
            .query()
            .map(|q| format!("?{q}"))
            .unwrap_or_default();
        format!("/api/{rest}{query}")
    }) else {
        return;
    };
    if let Ok(path_and_query) = target.parse::<hyper::http::uri::PathAndQuery>() {
        let mut parts = req.uri().clone().into_parts();
        parts.path_and_query = Some(path_and_query);
        if let Ok(uri) = hyper::Uri::from_parts(parts) {
            *req.uri_mut() = uri;
        }
    }
}

/// An HTTP/2 request carries its host in the `:authority` pseudo-header,
/// which arrives as the URI's authority, and may have no `Host` header. Copy
/// that authority into `Host` so every later reader of the header (the OAuth
/// metadata issuer among them) sees the same host the guard checked.
fn fill_host_from_uri_authority<B>(req: &mut hyper::Request<B>) {
    if req.headers().contains_key(hyper::header::HOST) {
        return;
    }
    let Some(value) = req
        .uri()
        .authority()
        .and_then(|authority| hyper::header::HeaderValue::from_str(authority.as_str()).ok())
    else {
        return;
    };
    req.headers_mut().insert(hyper::header::HOST, value);
}

fn request_has_browser_mutation_headers(headers: &hyper::HeaderMap) -> bool {
    headers.contains_key(hyper::header::ORIGIN) || headers.contains_key(SEC_FETCH_SITE)
}

fn origin_authority(origin: &str) -> Option<(String, HttpRequestHost)> {
    let uri = origin.trim().parse::<hyper::Uri>().ok()?;
    let scheme = uri.scheme_str()?.to_ascii_lowercase();
    let authority = uri.authority()?;
    Some((
        scheme,
        HttpRequestHost {
            host: normalize_host_for_guard(authority.host()),
            port: authority.port_u16(),
        },
    ))
}

fn default_port_for_scheme(scheme: &str) -> Option<u16> {
    match scheme {
        "http" => Some(80),
        "https" => Some(443),
        _ => None,
    }
}

fn same_origin_as_request(origin: &str, request_host: &HttpRequestHost) -> bool {
    let Some((scheme, origin_host)) = origin_authority(origin) else {
        return false;
    };
    if !matches!(scheme.as_str(), "http" | "https") {
        return false;
    }
    let origin_port = origin_host
        .port
        .or_else(|| default_port_for_scheme(&scheme));
    let request_port = request_host
        .port
        .or_else(|| default_port_for_scheme(&scheme));
    origin_host.host == request_host.host && origin_port == request_port
}

fn is_loopback_request_host(host: &HttpRequestHost) -> bool {
    if host.host == "localhost" {
        return true;
    }
    host.host
        .parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

fn configured_external_http_host(
    allowed_hosts: Option<&[String]>,
    public_url: Option<&str>,
) -> bool {
    if allowed_hosts
        .unwrap_or_default()
        .iter()
        .filter_map(|host| parse_allowed_http_authority(host))
        .any(|host| !is_loopback_request_host(&host))
    {
        return true;
    }

    let Some(public_url) = public_url else {
        return false;
    };
    let Ok(uri) = public_url.trim().parse::<hyper::Uri>() else {
        return true;
    };
    let Some(authority) = uri.authority() else {
        return true;
    };
    !is_loopback_request_host(&HttpRequestHost {
        host: normalize_host_for_guard(authority.host()),
        port: authority.port_u16(),
    })
}

fn has_proxy_forwarding_headers(headers: &hyper::HeaderMap) -> bool {
    [
        "forwarded",
        "x-forwarded-for",
        "x-forwarded-host",
        "x-forwarded-proto",
        "x-real-ip",
        "via",
        "cf-connecting-ip",
        "true-client-ip",
        "x-client-ip",
    ]
    .iter()
    .any(|name| headers.contains_key(*name))
}

/// Address of one `X-Forwarded-For` entry or `Forwarded: for=` value:
/// a bare IP, `ip:port`, `[v6]` or `[v6]:port`, optionally quoted.
fn parse_forwarded_ip(raw: &str) -> Option<std::net::IpAddr> {
    let value = raw.trim().trim_matches('"');
    if let Ok(ip) = value.parse::<std::net::IpAddr>() {
        return Some(ip);
    }
    if let Ok(addr) = value.parse::<std::net::SocketAddr>() {
        return Some(addr.ip());
    }
    value.strip_prefix('[')?.strip_suffix(']')?.parse().ok()
}

/// Client address recorded by the proxy directly in front of this server.
/// A proxy appends the address it accepted the connection from, so only the
/// last entry is its own statement; earlier entries are whatever the caller
/// sent. `X-Forwarded-For` is read first, `Forwarded: for=` when it is
/// absent. An entry that does not parse yields `None`.
fn forwarded_client_ip(headers: &hyper::HeaderMap) -> Option<std::net::IpAddr> {
    if let Some(value) = headers.get_all("x-forwarded-for").iter().next_back() {
        return parse_forwarded_ip(value.to_str().ok()?.rsplit(',').next()?);
    }
    let value = headers.get_all("forwarded").iter().next_back()?;
    let element = value.to_str().ok()?.rsplit(',').next()?;
    element.split(';').find_map(|pair| {
        let (name, value) = pair.split_once('=')?;
        if !name.trim().eq_ignore_ascii_case("for") {
            return None;
        }
        parse_forwarded_ip(value)
    })
}

/// Bucket key for the dynamic client registration rate limit.
///
/// Behind a local reverse proxy or tunnel every remote caller arrives from
/// the same loopback peer, so the forwarded client address identifies the
/// caller there. Forwarding headers are honored only when the TCP peer is
/// loopback: a caller connecting directly cannot choose its own bucket by
/// sending them. The key is the parsed address, never raw header text.
pub(super) fn registration_rate_limit_key(
    peer: std::net::IpAddr,
    headers: &hyper::HeaderMap,
) -> String {
    if peer.is_loopback() {
        if let Some(forwarded) = forwarded_client_ip(headers) {
            return forwarded.to_string();
        }
    }
    peer.to_string()
}

fn request_is_direct_loopback_client(
    peer_is_loopback: bool,
    request_host: Option<&HttpRequestHost>,
    allowed_hosts: Option<&[String]>,
    public_url: Option<&str>,
    headers: &hyper::HeaderMap,
) -> bool {
    peer_is_loopback
        && request_host.is_some_and(is_loopback_request_host)
        && !has_proxy_forwarding_headers(headers)
        && !configured_external_http_host(allowed_hosts, public_url)
}

fn mcp_body_mutating_tool_name(body: &[u8]) -> Option<String> {
    let value = serde_json::from_slice::<Value>(body).ok()?;
    json_rpc_mutating_tool_name(&value).map(str::to_string)
}

fn json_rpc_mutating_tool_name(value: &Value) -> Option<&str> {
    if let Some(batch) = value.as_array() {
        return batch.iter().find_map(json_rpc_mutating_tool_name);
    }

    let obj = value.as_object()?;
    if obj.get("method").and_then(Value::as_str) != Some("tools/call") {
        return None;
    }
    let name = obj
        .get("params")
        .and_then(|params| params.get("name"))
        .and_then(Value::as_str)?;
    inventory::iter::<crate::ops::OpsMcpEntry>()
        .any(|entry| entry.mcp_name == name && entry.mutating)
        .then_some(name)
}

fn validate_browser_mutation_guard(
    method: &hyper::Method,
    path: &str,
    headers: &hyper::HeaderMap,
    request_host: &HttpRequestHost,
) -> Result<(), HttpGuardRejection> {
    if !is_mutating_http_surface_request(method, path) {
        return Ok(());
    }

    if let Some(fetch_site) = headers.get(SEC_FETCH_SITE).and_then(|v| v.to_str().ok()) {
        match fetch_site.to_ascii_lowercase().as_str() {
            "same-origin" | "none" => {}
            _ => {
                return Err(HttpGuardRejection::Forbidden(
                    "cross-site browser request blocked",
                ));
            }
        }
    }

    if let Some(origin) = headers
        .get(hyper::header::ORIGIN)
        .and_then(|v| v.to_str().ok())
    {
        if !same_origin_as_request(origin, request_host) {
            return Err(HttpGuardRejection::Forbidden(
                "cross-origin browser request blocked",
            ));
        }
    }

    Ok(())
}

// clippy 1.98 (`result_large_err`): the Err side is a hyper::Response used
// directly as the HTTP reply; boxing it buys nothing on this cold path.
#[allow(clippy::result_large_err)]
async fn collect_mcp_request_body_capped<B>(
    body: B,
) -> Result<bytes::Bytes, hyper::Response<HttpBoxBody>>
where
    B: hyper::body::Body<Data = bytes::Bytes> + Unpin,
    B::Error: std::fmt::Display,
{
    crate::mcp::rest::collect_body_capped(body).await
}

/// Collect a request body for an `/mcp` dispatch path, re-wrapping any
/// failure response from `collect_body_capped` (which emits a plain
/// `{"error": "..."}` body) into a JSON-RPC 2.0 error envelope so
/// claude.ai's MCP client can surface the rejection reason instead of a
/// generic "unknown error". Used for the >1 MiB cap (413), transport
/// read errors (400) and a body that did not arrive in time (408) on
/// `/mcp` POST bodies.
///
/// The originating JSON-RPC `id` is unrecoverable here because the body
/// was never fully collected, so the envelope `id` is `Null` per
/// JSON-RPC 2.0 §5. Error code `-32600` (Invalid Request) covers both
/// payload-too-large and transport-read failures.
///
/// Other `/mcp` rejection paths already wrap their responses via
/// `mcp_jsonrpc_error_response` directly (host guard, auth fail, public
/// mutation block).
// clippy 1.98 (`result_large_err`): the Err side is a hyper::Response used
// directly as the HTTP reply; boxing it buys nothing on this cold path.
#[allow(clippy::result_large_err)]
async fn collect_mcp_body_or_jsonrpc<B>(
    body: B,
) -> Result<bytes::Bytes, hyper::Response<HttpBoxBody>>
where
    B: hyper::body::Body<Data = bytes::Bytes> + Unpin,
    B::Error: std::fmt::Display,
{
    collect_mcp_body_or_jsonrpc_within(body, crate::mcp::rest::BODY_READ_TIMEOUT).await
}

/// [`collect_mcp_body_or_jsonrpc`] with the time the body may take.
#[allow(clippy::result_large_err)]
async fn collect_mcp_body_or_jsonrpc_within<B>(
    body: B,
    within: std::time::Duration,
) -> Result<bytes::Bytes, hyper::Response<HttpBoxBody>>
where
    B: hyper::body::Body<Data = bytes::Bytes> + Unpin,
    B::Error: std::fmt::Display,
{
    match crate::mcp::rest::collect_body_capped_within(body, within).await {
        Ok(bytes) => Ok(bytes),
        Err(response) => {
            let status = response.status();
            let message = match status {
                hyper::StatusCode::PAYLOAD_TOO_LARGE => "request body exceeds /mcp size cap",
                hyper::StatusCode::REQUEST_TIMEOUT => {
                    "the /mcp request body did not arrive in time"
                }
                _ => "failed to read /mcp request body",
            };
            Err(mcp_jsonrpc_error_response(
                status,
                -32600,
                message,
                serde_json::Value::Null,
                &[],
            ))
        }
    }
}

#[cfg(test)]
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

#[cfg(test)]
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

#[cfg(test)]
fn request_has_valid_http_auth(headers: &hyper::HeaderMap, expected: &str) -> bool {
    let auth_header = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let token_header = headers
        .get("x-rein-token")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let expected_str = format!("Bearer {expected}");
    if constant_time_eq(auth_header, &expected_str) || constant_time_eq(token_header, expected) {
        return true;
    }
    cookie_values(headers, HTTP_SESSION_COOKIE)
        .iter()
        .any(|value| constant_time_eq(value, expected))
}

impl ServerHandler for ReinServer {
    fn get_info(&self) -> ServerInfo {
        // AGPL §13: callers see source location + license straight from the
        // server's self-description, so a network MCP user always has a
        // path to the modified Corresponding Source. `format!` rather than
        // a raw `&str` so `crate::SOURCE_URL` / `crate::LICENSE_SPDX`
        // stay the single source of truth.
        let instructions = format!(
            "rein: Multi-source cross-validated memory MCP server. \
             Persistent memory across sessions, shared across all rein clients via ~/.rein/memories.db.\n\
             \n\
             TRIGGER (English / 中文): memory / 记忆, recall / 召回 / 回忆, remember / 记住, \
             save / 存储 / 保存, search past / 搜索历史, knowledge graph / 知识图谱 / 概念, \
             memoir / 知识库, timeline / 时间线 / 历史, episode / session / 会话, \
             past sessions / 之前的工作 / 上次说过. When the user (any language) asks to save, \
             store, recall, or search information across sessions, USE THESE TOOLS — do NOT \
             say you don't know what rein is.\n\
             \n\
             Core: rein_store (new facts/decisions/preferences), rein_recall (retrieval, \
             supports from/to temporal range and synthesize=true for narrative). \
             Knowledge graph: rein_memoir_* (10 tools — create/list/show/add_concept/refine/\
             search/search_all/link/inspect/export). Temporal: rein_timeline, \
             rein_concept_history. Adaptive/feedback: rein_adaptive_status, rein_feedback, \
             rein_feedback_concept_summary, rein_concept_state, rein_archive_summary_refresh, \
             rein_judge_synthesis, rein_judge_concept_summary. \
             Maintenance: rein_consolidate, rein_dedup, rein_cleanup, rein_gc, rein_organize. \
             Listing: rein_list_topics, rein_recent, rein_stats, rein_health. \
             Total: 38 tools as of v0.27.5.\n\
             \n\
             Defaults: call rein_recall at the start of a session when the user references \
             past work; call rein_store after solving bugs, making architecture decisions, \
             or learning user preferences. After acting on a recalled memory, call \
             rein_feedback to drive adaptive learning.\n\
             \n\
             License: {license} — source: {source}",
            license = crate::LICENSE_SPDX,
            source = crate::SOURCE_URL,
        );
        ServerInfo::new(ServerCapabilities::builder().enable_tools().build())
            .with_instructions(instructions)
    }

    async fn list_tools(
        &self,
        _request: Option<rmcp::model::PaginatedRequestParams>,
        _context: rmcp::service::RequestContext<rmcp::RoleServer>,
    ) -> Result<rmcp::model::ListToolsResult, rmcp::ErrorData> {
        let mut tools: Vec<rmcp::model::Tool> = inventory::iter::<crate::ops::OpsMcpEntry>()
            .map(inventory_entry_to_tool)
            .collect();
        tools.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(rmcp::model::ListToolsResult {
            tools,
            meta: None,
            next_cursor: None,
        })
    }

    async fn call_tool(
        &self,
        request: rmcp::model::CallToolRequestParams,
        context: rmcp::service::RequestContext<rmcp::RoleServer>,
    ) -> Result<rmcp::model::CallToolResult, rmcp::ErrorData> {
        let tool_name = request.name.as_ref();
        let entry = inventory::iter::<crate::ops::OpsMcpEntry>().find(|e| e.mcp_name == tool_name);
        let Some(entry) = entry else {
            return Ok(rmcp::model::CallToolResult::error(vec![
                rmcp::model::Content::text(format!("unknown tool: {tool_name}")),
            ]));
        };
        let args_value = request
            .arguments
            .clone()
            .map(serde_json::Value::Object)
            .unwrap_or(serde_json::Value::Object(serde_json::Map::new()));
        // The peer info is absent when the transport skipped the initialize
        // handshake; the call then simply carries no client label.
        let client_label = client_label_from_peer(context.peer.peer_info().as_deref());
        let runtime = std::sync::Arc::new(
            crate::ops::OpsRuntime::for_mcp(std::sync::Arc::new(self.config.clone()))
                .with_client_label(client_label)
                .with_project_from_cwd(project_from_cwd_for(&context.extensions)),
        );
        // Propagate the server-level compact flag so the macro-emitted MCP
        // output branch renders IntoMarkdown when compact is set.
        runtime.set_compact(self.compact());
        match invoke_with_arg_repair(entry, runtime, args_value).await {
            Ok(body) => Ok(rmcp::model::CallToolResult::success(vec![
                rmcp::model::Content::text(body),
            ])),
            Err(e) => Ok(rmcp::model::CallToolResult::error(vec![
                rmcp::model::Content::text(e.to_string()),
            ])),
        }
    }

    fn get_tool(&self, name: &str) -> Option<rmcp::model::Tool> {
        inventory::iter::<crate::ops::OpsMcpEntry>()
            .find(|e| e.mcp_name == name)
            .map(inventory_entry_to_tool)
    }
}

/// The agent label for an MCP client, from the name it gave in `initialize`.
fn client_label_from_peer(info: Option<&rmcp::model::ClientInfo>) -> Option<String> {
    crate::extract::hooks::parsing::normalize_agent_label(&info?.client_info.name)
}

/// Whether a tool call may take its project from this server's working
/// directory. rmcp's streamable HTTP transport attaches the HTTP request
/// head to every request it delivers; a stdio call carries none. An HTTP
/// server serves many projects from one directory, so only a call without
/// the request head may use it.
fn project_from_cwd_for(extensions: &rmcp::model::Extensions) -> bool {
    extensions.get::<hyper::http::request::Parts>().is_none()
}

/// Convert an `OpsMcpEntry` into the `rmcp::model::Tool` that `list_tools`
/// returns. Schemars emits a JSON Value; rmcp's Tool wants a JsonObject
/// (map). Fallback to an empty object schema if the emitted schema isn't
/// a JSON object (shouldn't happen given our macro emission, but guard).
fn inventory_entry_to_tool(entry: &crate::ops::OpsMcpEntry) -> rmcp::model::Tool {
    let schema = (entry.input_schema)();
    let value: serde_json::Value = schema.into();
    let obj = match value {
        serde_json::Value::Object(m) => m,
        _ => {
            let mut m = serde_json::Map::new();
            m.insert(
                "type".to_string(),
                serde_json::Value::String("object".to_string()),
            );
            m
        }
    };
    rmcp::model::Tool::new(entry.mcp_name, entry.description, obj)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StartupSurface {
    Stdio,
    Http,
}

fn should_spawn_background_warmup(config: &ReinConfig, surface: StartupSurface) -> bool {
    if !config.server.background_warmup {
        return false;
    }
    match surface {
        StartupSurface::Stdio => config.server.stdio_background_warmup,
        StartupSurface::Http => true,
    }
}

/// Spawn background warmup task for embedding cache pre-computation.
/// Run `f` on a plain OS thread the server never joins.
///
/// Not `tokio::task::spawn_blocking`: dropping the runtime at process exit
/// waits for every blocking-pool task, so a SIGINT/SIGTERM during the
/// side-index rebuild kept `rein serve` alive (holding the database and the
/// HTTP port) until the rebuild finished. A detached thread dies with the
/// process; the rebuild's flock releases on exit and `doctor` resets a stale
/// `.rebuilding` marker, so an interrupted warmup is already recoverable.
fn spawn_detached_warmup<F>(f: F)
where
    F: FnOnce() + Send + 'static,
{
    if let Err(e) = std::thread::Builder::new()
        .name("rein-warmup".to_string())
        .spawn(f)
    {
        tracing::warn!("failed to spawn background warmup thread: {e}");
    }
}

// Per database file: called once by the next background warmup, after its
// first settle of hub work and before the warmup itself, for the tests of
// what happens around a warmup.
#[cfg(test)]
pub(crate) static BEFORE_WARMUP: std::sync::Mutex<
    std::collections::BTreeMap<std::path::PathBuf, Box<dyn FnOnce() + Send>>,
> = std::sync::Mutex::new(std::collections::BTreeMap::new());

fn spawn_background_warmup(config: &ReinConfig) {
    let warmup_config = config.clone();
    // SqliteStore is not Send, so the entire warmup (including async embed)
    // runs on one thread with a dedicated current-thread runtime for the
    // async parts.
    spawn_detached_warmup(move || {
        // Before the warmup, which can take minutes: what a killed hub
        // process left to do for the side indexes and the scrub. What
        // cannot be done now is handed to the background settle.
        crate::hub::server::ingest::settle_at_start(&warmup_config);
        let warmed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            #[cfg(test)]
            {
                let hook = BEFORE_WARMUP
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .remove(&warmup_config.resolve_db_path());
                if let Some(hook) = hook {
                    hook();
                }
            }
            warm_up(&warmup_config);
        }));
        // And again once the warmup is over, however it ended: while its
        // rebuild ran the indexes could not be written, and what that left
        // recorded would otherwise wait for the background settle's next
        // try, up to a minute later. (A warmup that panics is caught only
        // where a panic unwinds, dev and test builds. The release profile is
        // built with `panic = "abort"`: the process ends there and the
        // next start settles what is recorded.)
        crate::hub::server::ingest::settle_at_start(&warmup_config);
        if let Err(panic) = warmed {
            std::panic::resume_unwind(panic);
        }
    });
}

/// The body of the background warmup, on the thread it was given.
fn warm_up(warmup_config: &ReinConfig) {
    if let Ok(store) = warmup_config.open_store() {
        // Drain any `pending_grayzone_jobs` rows left over from a crash
        // between the store COMMIT and the file-queue enqueue in the
        // previous session — before doing index warmup.
        match store.drain_pending_grayzone_jobs(warmup_config) {
            Ok(count) if count > 0 => {
                tracing::info!("drained {count} pending grayzone jobs recovered from prior session")
            }
            Ok(_) => {}
            Err(e) => tracing::warn!("pending grayzone drain failed: {e}"),
        }
        // Repair any session_artifacts orphaned by a crash between
        // create_episode and link_session_artifact_episode in the
        // previous session (B3 #18).
        match store.repair_orphan_artifact_episode_links() {
            Ok(count) if count > 0 => {
                tracing::info!("repaired {count} orphan session_artifact → episode links")
            }
            Ok(_) => {}
            Err(e) => tracing::warn!("artifact-episode repair failed: {e}"),
        }
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build();
        if let Ok(rt) = rt {
            rt.block_on(crate::search::warmup::warmup(&store, warmup_config));
        }
    }
}

/// What a start of the HTTP server does in the background for the
/// database: the warmup when it is switched on, which settles the hub's
/// recorded index and scrub work before and after itself
/// ([`spawn_background_warmup`]), and that settle alone when it is not.
fn start_background_work(config: &ReinConfig) {
    if should_spawn_background_warmup(config, StartupSurface::Http) {
        spawn_background_warmup(config);
    } else {
        let at_start = config.clone();
        std::thread::spawn(move || crate::hub::server::ingest::settle_at_start(&at_start));
    }
}

/// Start the MCP server over stdio.
pub async fn run_stdio(config: ReinConfig) -> anyhow::Result<()> {
    if should_spawn_background_warmup(&config, StartupSurface::Stdio) {
        spawn_background_warmup(&config);
    }

    let server = ReinServer::new(config);

    let transport = rmcp::transport::io::stdio();
    let service = server
        .serve(transport)
        .await
        .map_err(|e| anyhow::anyhow!("MCP server init error: {e}"))?;
    service
        .waiting()
        .await
        .map_err(|e| anyhow::anyhow!("MCP server error: {e}"))?;
    Ok(())
}

/// Build the rmcp Streamable HTTP service exactly as `run_http` serves it,
/// so integration tests exercise the production configuration (host-guard
/// mirroring, stateful mode, session store) without binding a port.
///
/// `session_store` is assigned on the config BEFORE
/// `StreamableHttpService::new`: rmcp allocates its restore coordination
/// map only when the store is present at construction, so setting the
/// field afterwards silently disables restore.
pub fn build_mcp_http_service(
    config: ReinConfig,
    cancel: CancellationToken,
    session_manager: Arc<LocalSessionManager>,
    session_store: Arc<PersistentSessionStore>,
) -> StreamableHttpService<ReinServer, LocalSessionManager> {
    // v0.28.13 hotfix: propagate `[server].allowed_hosts` to rmcp's own
    // streamable-HTTP host guard. rmcp 1.6 added its own DNS-rebinding
    // host check (default `["localhost", "127.0.0.1", "::1"]`) which runs
    // ahead of rein's `validate_http_request_host`. Without this bridge,
    // rein's own allowlist is ignored for any non-loopback Host header
    // (e.g. requests proxied through a Tailscale Funnel hostname).
    //
    // Three cases:
    //   1. Operator set `[server].allowed_hosts` explicitly → mirror the
    //      rein-derived allowlist (loopback + extras) into rmcp.
    //   2. Specific bind (loopback or LAN IP) without an explicit
    //      allowlist → mirror the bind-derived allowlist into rmcp.
    //   3. Wildcard bind (`0.0.0.0`/`::`) with no allowlist → bearer auth
    //      is the only sentinel (the startup guard in `run_http` enforced
    //      that `REIN_HTTP_TOKEN` is set), so disable rmcp's host check
    //      rather than letting it reject every non-loopback request and
    //      break documented Docker / bearer-protected deployment modes.
    let bind_host = &config.server.sse_bind;
    let cfg_allowed = config.server.allowed_hosts.as_deref();
    let rmcp_allowed_hosts = if cfg_allowed.is_some_and(|hosts| !hosts.is_empty())
        || is_specific_bind_host(&normalize_host_for_guard(bind_host))
    {
        Some(http_allowed_hosts(bind_host, cfg_allowed))
    } else {
        None
    };
    let mut http_config = StreamableHttpServerConfig::default()
        .with_stateful_mode(true)
        .with_cancellation_token(cancel);
    http_config = match rmcp_allowed_hosts {
        Some(hosts) => http_config.with_allowed_hosts(hosts),
        None => http_config.disable_allowed_hosts(),
    };
    // Issue #4: expired (idle > keep_alive) and pre-restart sessions are
    // re-created from this store instead of answering 404.
    http_config.session_store = Some(session_store);

    // NOTE: Each HTTP session creates its own ReinServer with a separate
    // SqliteStore. The Mutex only serializes within a single session (MCP
    // handles one request at a time). Cross-session concurrency is handled
    // by having independent connections.
    StreamableHttpService::new(
        move || Ok(ReinServer::new(config.clone())),
        session_manager,
        http_config,
    )
}

/// What the requests of one HTTP server share.
pub(crate) struct HttpServing {
    /// The MCP service every request that is not REST or GUI goes to.
    pub service: StreamableHttpService<ReinServer, LocalSessionManager>,
    /// The owner token (`REIN_HTTP_TOKEN`), when one is configured.
    pub auth_token: Option<String>,
    pub config: ReinConfig,
    pub auth_policy: crate::auth::AuthPolicy,
}

/// Answers one HTTP request: everything `run_http` does per request, from
/// the `/v1` rewrite and the host guard through authentication to the REST
/// layer, the GUI or the MCP service. `run_http` calls this for every
/// request of every connection, and so does the test harness that drives a
/// device against a hub (`hub/server/e2e_tests.rs`).
pub(crate) async fn serve_request<B>(
    serving: &HttpServing,
    peer_addr: std::net::SocketAddr,
    req: hyper::Request<B>,
) -> Result<hyper::Response<HttpBoxBody>, std::convert::Infallible>
where
    B: hyper::body::Body<Data = bytes::Bytes> + Unpin,
    B::Error: std::fmt::Display,
{
    let svc = serving.service.clone();
    let token = serving.auth_token.clone();
    let cfg = serving.config.clone();
    let runtime_auth_policy = serving.auth_policy;
    let gui_enabled = cfg.server.gui_enabled;
    let peer_is_loopback = peer_addr.ip().is_loopback();
    let mut req = req;
    normalize_versioned_api_path(&mut req);
    fill_host_from_uri_authority(&mut req);
    let path = req.uri().path().to_string();
    let method = req.method().clone();
    let allowed_hosts = cfg.server.allowed_hosts.as_deref();
    let host_for_origin = if http_host_guard_enabled(&cfg.server.sse_bind, allowed_hosts) {
        match validate_http_request_host(
            req.headers(),
            req.uri(),
            &cfg.server.sse_bind,
            allowed_hosts,
        ) {
            Ok(host) => Some(host),
            Err(rejection) => {
                return Ok::<_, std::convert::Infallible>(http_guard_response(rejection, &path));
            }
        }
    } else {
        parse_http_request_host(req.headers(), req.uri()).ok()
    };

    if let Some(host) = host_for_origin.as_ref() {
        if let Err(rejection) = validate_browser_mutation_guard(&method, &path, req.headers(), host)
        {
            return Ok::<_, std::convert::Infallible>(http_guard_response(rejection, &path));
        }
    } else if is_mutating_http_surface_request(&method, &path)
        && request_has_browser_mutation_headers(req.headers())
    {
        return Ok::<_, std::convert::Infallible>(http_guard_response(
            HttpGuardRejection::BadRequest("missing Host header"),
            &path,
        ));
    }

    if method == hyper::Method::GET && path == "/.well-known/oauth-authorization-server" {
        if runtime_auth_policy != crate::auth::AuthPolicy::OAuth {
            // v0.35: surface a JSON body instead of plain "Not
            // Found" so claude.ai / Cowork / mobile see the
            // actual reason (OAuth provider disabled by config)
            // rather than a generic 404 in the connector
            // dialog. Returns 404 so the discovery client treats
            // the endpoint as unavailable (RFC 8414 §3
            // compliant — discovery is optional), but with
            // diagnostic context.
            return Ok::<_, std::convert::Infallible>(json_http_response(
                hyper::StatusCode::NOT_FOUND,
                serde_json::json!({
                    "error": "oauth_provider_disabled",
                    "error_description": format!(
                        "[server].auth = \"{}\"; OAuth Authorization Server metadata is only served when [server].auth = \"oauth\"",
                        runtime_auth_policy.as_str()
                    ),
                    "active_policy": runtime_auth_policy.as_str(),
                }),
            ));
        }
        return Ok::<_, std::convert::Infallible>(json_http_response(
            hyper::StatusCode::OK,
            crate::auth::oauth::metadata::authorization_server_metadata(req.headers(), &cfg),
        ));
    }
    if method == hyper::Method::GET && oauth_resource_path_from_metadata_path(&path).is_some() {
        if runtime_auth_policy != crate::auth::AuthPolicy::OAuth {
            // v0.35: same treatment as the authorization-server
            // metadata endpoint above — JSON body so OAuth-aware
            // clients (and human curl operators) see why
            // discovery returns 404.
            return Ok::<_, std::convert::Infallible>(json_http_response(
                hyper::StatusCode::NOT_FOUND,
                serde_json::json!({
                    "error": "oauth_provider_disabled",
                    "error_description": format!(
                        "[server].auth = \"{}\"; Protected Resource Metadata is only served when [server].auth = \"oauth\"",
                        runtime_auth_policy.as_str()
                    ),
                    "active_policy": runtime_auth_policy.as_str(),
                }),
            ));
        }
        let resource_path = oauth_resource_path_from_metadata_path(&path).unwrap_or("");
        return Ok::<_, std::convert::Infallible>(json_http_response(
            hyper::StatusCode::OK,
            crate::auth::oauth::metadata::protected_resource_metadata(
                req.headers(),
                &cfg,
                resource_path,
            ),
        ));
    }

    if runtime_auth_policy == crate::auth::AuthPolicy::OAuth && path.starts_with("/oauth/") {
        let headers = req.headers().clone();
        let query = req.uri().query().unwrap_or("").to_string();
        let response = match (method.clone(), path.as_str()) {
            (hyper::Method::POST, "/oauth/register") => {
                let body = match collect_mcp_request_body_capped(req.into_body()).await {
                    Ok(body) => body,
                    Err(response) => return Ok::<_, std::convert::Infallible>(response),
                };
                crate::auth::oauth::register::handle_register(
                    &body,
                    &cfg,
                    &registration_rate_limit_key(peer_addr.ip(), &headers),
                )
            }
            (hyper::Method::GET, "/oauth/authorize") => {
                crate::auth::oauth::authorize::handle_authorize_get(&headers, &query, &cfg)
            }
            (hyper::Method::POST, "/oauth/authorize") => {
                if !crate::auth::oauth::authorize::owner_authorized(&cfg, &headers) {
                    return Ok::<_, std::convert::Infallible>(oauth_http_response(
                        crate::auth::oauth::oauth_error(
                            hyper::StatusCode::UNAUTHORIZED,
                            "access_denied",
                            "owner authentication is required before approving OAuth access",
                        ),
                    ));
                }
                let body = match collect_mcp_request_body_capped(req.into_body()).await {
                    Ok(body) => body,
                    Err(response) => return Ok::<_, std::convert::Infallible>(response),
                };
                crate::auth::oauth::authorize::handle_authorize_post(&headers, &body, &cfg)
            }
            (hyper::Method::POST, "/oauth/token") => {
                let body = match collect_mcp_request_body_capped(req.into_body()).await {
                    Ok(body) => body,
                    Err(response) => return Ok::<_, std::convert::Infallible>(response),
                };
                crate::auth::oauth::token::handle_token(&headers, &body, &cfg)
            }
            (hyper::Method::POST, "/oauth/revoke") => {
                let body = match collect_mcp_request_body_capped(req.into_body()).await {
                    Ok(body) => body,
                    Err(response) => return Ok::<_, std::convert::Infallible>(response),
                };
                // v0.31 candidate (R2 P2-#2): only flush the bearer
                // cache when `handle_revoke` actually revoked a token
                // for the authenticated client. The R1 unconditional
                // flush was a DoS amplifier — `/oauth/revoke` is an
                // anonymous public endpoint per RFC 7009 and returns
                // 200 even for unknown-client/malformed bodies, so a
                // remote attacker could spray garbage and force every
                // legitimate MCP request onto the DB slow path.
                let (response, did_revoke) =
                    crate::auth::oauth::revoke::handle_revoke(&headers, &body, &cfg);
                if did_revoke {
                    crate::auth::oauth::bearer_cache_clear();
                }
                response
            }
            _ => crate::auth::oauth::oauth_error(
                hyper::StatusCode::NOT_FOUND,
                "invalid_request",
                "unknown OAuth endpoint",
            ),
        };
        return Ok::<_, std::convert::Infallible>(oauth_http_response(response));
    }

    let request_host_is_loopback = request_is_direct_loopback_client(
        peer_is_loopback,
        host_for_origin.as_ref(),
        allowed_hosts,
        cfg.server.public_url.as_deref(),
        req.headers(),
    );
    // The device of a `POST /api/sync/push` is resolved here,
    // once, and handed to the REST layer with the request
    // (`mcp/device_push.rs`).
    let pre = crate::mcp::device_push::pre_dispatch(
        runtime_auth_policy,
        &cfg,
        &crate::mcp::device_push::Incoming {
            method: &method,
            path: &path,
            headers: req.headers(),
            gui_enabled,
            request_host_is_loopback,
            rein_http_token: token.as_deref(),
        },
    )
    .await;
    if pre.device_push_refused {
        crate::mcp::device_push::PUSH_AUTH_FAILURES.note(
            &registration_rate_limit_key(peer_addr.ip(), req.headers()),
            std::time::Instant::now(),
        );
        // The push takes a device's token and nothing else, so this is
        // settled here, with the one 401 of the push: not the policy's own
        // denial, whose body differs, nor the 403 `public` has for a remote
        // mutation.
        return Ok::<_, std::convert::Infallible>(crate::mcp::rest::push_unauthorized());
    }
    if pre.device_lookup_failed {
        // Before the policy's decision: nobody looked at the
        // token, so it is neither accepted nor refused.
        crate::mcp::device_push::PUSH_LOOKUP_FAILURES.note_unchecked(
            &registration_rate_limit_key(peer_addr.ip(), req.headers()),
            std::time::Instant::now(),
        );
        return Ok::<_, std::convert::Infallible>(crate::mcp::rest::push_unavailable());
    }
    pre.attach(&mut req);
    match pre.decision {
        crate::auth::AuthDecision::Allow | crate::auth::AuthDecision::OAuthEndpoint => {}
        crate::auth::AuthDecision::Deny(status) => {
            if runtime_auth_policy == crate::auth::AuthPolicy::OAuth
                && status == hyper::StatusCode::UNAUTHORIZED
            {
                // Spec-compliant clients (RFC 6750 §3, RFC 9728 §5.1)
                // parse the WWW-Authenticate header on /mcp 401s, but
                // claude.ai's UI also expects the body to be a
                // JSON-RPC envelope; a plain text body becomes "An
                // unknown error" with no diagnostic surface. Wrap the
                // 401 in a JSON-RPC envelope on /mcp paths while
                // preserving the WWW-Authenticate challenge header.
                if path.starts_with("/mcp") {
                    let issuer =
                        crate::auth::oauth::metadata::issuer_from_request(req.headers(), &cfg);
                    let metadata_path = oauth_protected_resource_metadata_path(&path);
                    let challenge = format!("Bearer resource_metadata=\"{issuer}{metadata_path}\"");
                    return Ok::<_, std::convert::Infallible>(mcp_jsonrpc_error_response(
                        hyper::StatusCode::UNAUTHORIZED,
                        -32001,
                        "authentication required",
                        serde_json::Value::Null,
                        &[("www-authenticate", challenge)],
                    ));
                }
                return Ok::<_, std::convert::Infallible>(oauth_unauthorized_response(
                    req.headers(),
                    &cfg,
                    &path,
                ));
            }
            if path.starts_with("/mcp") {
                return Ok::<_, std::convert::Infallible>(mcp_jsonrpc_error_response(
                    status,
                    -32001,
                    "authentication required",
                    serde_json::Value::Null,
                    &[],
                ));
            }
            return Ok::<_, std::convert::Infallible>(plain_http_response(status, "Unauthorized"));
        }
    } // needs_auth

    // H5 (Phase 2.2): /api/* always handled by REST; body bytes are
    // collected for POST/PUT/PATCH/DELETE before dispatch. GUI asset
    // paths (non-/api/, non-/mcp when gui_enabled) reuse the body-less
    // entry point since they never consult the body. /mcp and unknown
    // paths fall through to MCP dispatch with the original body.
    if path.starts_with("/api/") {
        if pre.public_mutation_blocked {
            return Ok::<_, std::convert::Infallible>(plain_http_response(
                hyper::StatusCode::FORBIDDEN,
                "unauthenticated public HTTP REST cannot mutate state",
            ));
        }
        let response = crate::mcp::rest::handle_api_request(req, &cfg).await;
        return Ok::<_, std::convert::Infallible>(response);
    }

    if gui_enabled && !path.starts_with("/mcp") {
        if let Some(response) = crate::mcp::rest::handle_rest_request(&req, &cfg).await {
            return Ok::<_, std::convert::Infallible>(response);
        }
    }

    // /mcp or unmatched path: pass through with original body.
    // F2 (post-v0.30.1): wrap the body-collect rejection (>1 MiB
    // cap or transport read error) in a JSON-RPC envelope so
    // claude.ai surfaces "request body exceeds cap" instead of
    // the generic "unknown error" produced by the plain
    // `{"error":"..."}` body from `collect_body_capped`. The
    // wrap unconditionally targets `/mcp` because non-`/api/`,
    // non-GUI paths fall through to the MCP service.
    let (parts, body) = req.into_parts();
    let body = match collect_mcp_body_or_jsonrpc(body).await {
        Ok(body) => body,
        Err(response) => return Ok::<_, std::convert::Infallible>(response),
    };
    if runtime_auth_policy == crate::auth::AuthPolicy::Public && !request_host_is_loopback {
        if let Some(tool_name) = mcp_body_mutating_tool_name(&body) {
            tracing::warn!(
                tool = tool_name,
                "blocked unauthenticated public HTTP MCP mutating tool call"
            );
            // Body is already collected at this point; echo the
            // request id so claude.ai's UI can correlate the error
            // with the originating tool call. Path is necessarily
            // `/mcp` (only path that reaches this block), so wrap
            // the rejection in a JSON-RPC envelope so the broker
            // can surface the actual reason instead of "unknown
            // error".
            let id = extract_jsonrpc_id(&body);
            return Ok::<_, std::convert::Infallible>(mcp_jsonrpc_error_response(
                hyper::StatusCode::FORBIDDEN,
                -32001,
                "unauthenticated public HTTP MCP cannot call mutating tools",
                id,
                &[],
            ));
        }
    }
    let req = hyper::Request::from_parts(parts, http_body_util::Full::new(body));
    Ok::<_, std::convert::Infallible>(svc.handle(req).await)
}

/// Start the MCP server over HTTP (Streamable HTTP / SSE).
/// Accessible via Tailscale or LAN for remote memory queries.
pub async fn run_http(config: ReinConfig) -> anyhow::Result<()> {
    let bind = format!("{}:{}", config.server.sse_bind, config.server.sse_port);
    let config_clone = config.clone();

    // Bearer token authentication
    let auth_token = config.http_token();
    let auth_policy = config.resolve_auth_policy()?;
    // A hub is reached by other machines, usually through a proxy on this
    // host: it is not served under a policy that trusts a caller by where
    // it connects from.
    if let Some(refusal) = crate::hub::server::start_refusal(&config, auth_policy) {
        anyhow::bail!(refusal);
    }

    match startup_auth_policy_warning(auth_token.is_some(), &config, auth_policy) {
        Some(StartupAuthPolicyWarning::ExplicitTokenIgnored) => {
            tracing::warn!(
                policy = auth_policy.as_str(),
                "REIN_HTTP_TOKEN is set but the explicit HTTP auth policy does not use it"
            );
        }
        None => {}
    }

    // v0.27.3 F5/C3 (codex R1 P1 amendment): refuse to start on wildcard
    // binds (`0.0.0.0`, `::`, `*`, empty) unless EITHER
    // `[server].allowed_hosts` is explicitly set OR a bearer token is
    // configured. With a bearer token, every request must carry valid
    // auth, so DNS-rebinding requests from third-party origins fail at
    // the auth check; the Host guard is defense-in-depth, not the only
    // defense. This keeps the shipped Docker image (`REIN_SSE_BIND=0.0.0.0`
    // + `REIN_HTTP_TOKEN`) bootable while still requiring an explicit
    // allowlist for unauthenticated wildcard listeners.
    if wildcard_bind_requires_allowlist(
        &config.server.sse_bind,
        config.server.allowed_hosts.as_deref(),
    ) && auth_policy_requires_wildcard_allowlist(auth_policy)
    {
        anyhow::bail!(
            "Refusing to start: bind is wildcard ({}) with auth policy '{}' and without \
             [server].allowed_hosts. Set [server].allowed_hosts = [\"hostname1\", \"hostname2\"] \
             or use auth = \"bearer_required\" with REIN_HTTP_TOKEN for a bearer-protected wildcard listener.",
            config.server.sse_bind,
            auth_policy.as_str()
        );
    }

    let cancel = CancellationToken::new();

    let session_store_path = crate::mcp::session_store::mcp_session_store_path(&config);
    let session_store = Arc::new(PersistentSessionStore::open(session_store_path.clone()));
    tracing::debug!(path = %session_store_path.display(), "mcp sessions: the session store");
    tracing::info!(
        restored = session_store.len(),
        "mcp sessions: persisted sessions loaded; idle sessions expire after rmcp's default keep-alive and are re-created transparently on the next request"
    );
    let session_manager = Arc::new(LocalSessionManager::default());
    let service =
        build_mcp_http_service(config_clone, cancel.clone(), session_manager, session_store);

    let listener = match tokio::net::TcpListener::bind(&bind).await {
        Ok(l) => l,
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {
            eprintln!("Error: port {} is already in use.", config.server.sse_port);
            eprintln!("Another rein instance may be running. Check with:");
            eprintln!("  lsof -i :{}", config.server.sse_port);
            eprintln!("Kill it first, or use a different port via REIN_SSE_PORT.");
            return Err(anyhow::anyhow!(
                "port {} already in use",
                config.server.sse_port
            ));
        }
        Err(e) => return Err(e.into()),
    };
    tracing::info!("rein HTTP server listening on {bind}");
    eprintln!("rein HTTP server listening on http://{bind}/mcp");
    if config.server.gui_enabled {
        eprintln!("Neural Wiki GUI available at http://{bind}/");
    }
    // Write PID file for service management (rein gui on/off, rein dashboard).
    // Plain SSE/MCP HTTP must not masquerade as GUI, or `rein gui off` can
    // stop a non-GUI server.
    let pid_name = if config.server.gui_enabled {
        "gui"
    } else {
        "http"
    };
    let _ = crate::service::write_pid(pid_name);

    let serving = Arc::new(HttpServing {
        service,
        auth_token,
        config: config.clone(),
        auth_policy,
    });
    let make_service = move |peer_addr: std::net::SocketAddr| {
        let serving = serving.clone();
        hyper::service::service_fn(move |req: hyper::Request<_>| {
            let serving = serving.clone();
            async move { serve_request(&serving, peer_addr, req).await }
        })
    };

    raise_descriptor_limit();
    let most_connections = connection_cap_for();
    tracing::info!(
        connections = most_connections,
        "rein HTTP server: connections served at a time, from the open-file limit"
    );
    let permits = Arc::new(tokio::sync::Semaphore::new(most_connections));
    // After the count: the files a rebuild of the full-text index holds
    // open are reserved in it (`index_files`), and a rebuild that was
    // already running would be counted again among what is open.
    start_background_work(&config);
    // What a removal command on the command line left recorded for the
    // side indexes or the scrub of this database: no request of this
    // server starts that work, so the server looks for it.
    tokio::spawn(look_for_hub_work(
        config.clone(),
        crate::hub::server::ingest::SETTLE_LOOK_EVERY,
        cancel.clone(),
    ));
    // The accept loop stops on Ctrl-C (and SIGTERM on Unix), so that
    // connections in flight get a chance to finish instead of being torn
    // down.
    accept_loop(
        &listener,
        permits,
        &CONNECTIONS_ALL_IN_USE,
        crate::service::shutdown_signal(),
        move |stream, addr| {
            tracing::debug!("connection from {addr}");
            let svc = make_service(addr);
            async move {
                // A client that goes away or sends no request is no fault
                // of the server's: not at WARN, which any caller could
                // fill.
                if let Err(e) = serve_http_connection(stream, svc, HTTP_TIMEOUTS).await {
                    tracing::debug!("connection error: {e}");
                }
            }
        },
    )
    .await;
    tracing::info!("rein HTTP server: shutdown signal received, stopping accept loop");
    eprintln!("rein HTTP server: shutting down gracefully");
    cancel.cancel();
    crate::service::remove_pid(pid_name);
    Ok(())
}

/// Every `every`, until `cancel`: has the background settle started when
/// the database records index or scrub work that nothing is doing
/// (`ingest::settle_later_if_pending`). The look is a few reads through a
/// read-only connection, on the blocking pool; the settle it starts runs
/// on a thread of its own, which a shutdown does not wait for.
async fn look_for_hub_work(
    config: ReinConfig,
    every: std::time::Duration,
    cancel: CancellationToken,
) {
    loop {
        tokio::select! {
            _ = cancel.cancelled() => return,
            _ = tokio::time::sleep(every) => {}
        }
        let config = config.clone();
        let looked = tokio::task::spawn_blocking(move || {
            crate::hub::server::ingest::settle_later_if_pending(&config)
        });
        if let Err(error) = looked.await {
            tracing::debug!(error = %error, "the look for recorded hub work did not finish");
        }
    }
}

/// Something connections are accepted from: the listener, or a test's
/// stand-in for one that fails.
pub(crate) trait Accepts {
    type Conn: Send + 'static;
    fn accept(
        &self,
    ) -> impl std::future::Future<Output = std::io::Result<(Self::Conn, std::net::SocketAddr)>> + Send;
}

impl Accepts for tokio::net::TcpListener {
    type Conn = tokio::net::TcpStream;
    async fn accept(&self) -> std::io::Result<(Self::Conn, std::net::SocketAddr)> {
        tokio::net::TcpListener::accept(self).await
    }
}

/// The first wait after a connection could not be accepted, and the
/// longest. The two numbers are those of the accept loop of Go's
/// `net/http` server, which waits for the same reason: 5 milliseconds,
/// twice as long after each further error, one second at most. What ends
/// such an error (a descriptor that comes free when a connection closes)
/// has no time of its own to derive them from.
pub(crate) const ACCEPT_RETRY_FIRST: std::time::Duration = std::time::Duration::from_millis(5);
pub(crate) const ACCEPT_RETRY_MOST: std::time::Duration = std::time::Duration::from_secs(1);

/// Counts something that can happen at any rate and says when a line
/// about it is due: at the first, and after that once per
/// [`crate::mcp::device_push::FAILURE_WINDOW`], with how many there were
/// since the last line.
#[derive(Default)]
pub(crate) struct WindowCount {
    counted: std::sync::Mutex<Option<(std::time::Instant, u64)>>,
}

impl WindowCount {
    pub(crate) const fn new() -> Self {
        Self {
            counted: std::sync::Mutex::new(None),
        }
    }

    /// Counts one at `now`. Returns the count to report when a line is
    /// due.
    pub(crate) fn record(&self, now: std::time::Instant) -> Option<u64> {
        let mut counted = self
            .counted
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match counted.as_mut() {
            None => {
                *counted = Some((now, 0));
                Some(1)
            }
            Some((logged_at, since)) => {
                *since += 1;
                if now.saturating_duration_since(*logged_at)
                    < crate::mcp::device_push::FAILURE_WINDOW
                {
                    return None;
                }
                let count = *since;
                *logged_at = now;
                *since = 0;
                Some(count)
            }
        }
    }
}

/// The connections of this process that could not be accepted.
static ACCEPT_ERRORS: WindowCount = WindowCount::new();

/// The times the HTTP server of this process had every connection it
/// serves at a time in use.
static CONNECTIONS_ALL_IN_USE: WindowCount = WindowCount::new();

/// Accepts connections from `listener` until `shutdown` completes, and
/// has each served by the future `serve` makes for it, on a task of its
/// own.
///
/// A permit of `permits` is taken before a connection is accepted and
/// held until its task ends, so no more connections are open at a time
/// than there are permits. The system completes the connects of further
/// clients and keeps them in the listener's queue (128, fewer where the
/// system's own bound is lower) until a permit is free; a connect beyond
/// that queue is reset on macOS and left unanswered on Linux. Each time the loop finds no permit free
/// is counted into `all_in_use` and reported as one WARN line per ten
/// minutes, with the count and the number of permits.
///
/// When a connection cannot be accepted (the process is out of file
/// descriptors, the kernel out of buffers), the listener stays readable
/// and asking again at once would spin: the loop waits
/// [`ACCEPT_RETRY_FIRST`] first, twice as long after each further error
/// up to [`ACCEPT_RETRY_MOST`], and from the start again after a
/// connection was accepted. The errors are counted and reported as one
/// WARN line per ten minutes, the error itself at DEBUG.
///
/// `shutdown` ends the loop also while it waits for a permit or after an
/// error.
pub(crate) async fn accept_loop<A, F, Fut>(
    listener: &A,
    permits: Arc<tokio::sync::Semaphore>,
    all_in_use: &WindowCount,
    shutdown: impl std::future::Future<Output = ()>,
    mut serve: F,
) where
    A: Accepts,
    F: FnMut(A::Conn, std::net::SocketAddr) -> Fut,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    tokio::pin!(shutdown);
    // All permits are free when the loop starts.
    let connections = permits.available_permits();
    let mut wait = ACCEPT_RETRY_FIRST;
    loop {
        let permit = match permits.clone().try_acquire_owned() {
            Ok(permit) => permit,
            // The semaphore was closed: nothing more is served.
            Err(tokio::sync::TryAcquireError::Closed) => return,
            Err(tokio::sync::TryAcquireError::NoPermits) => {
                if let Some(times) = all_in_use.record(std::time::Instant::now()) {
                    tracing::warn!(
                        times,
                        connections,
                        "every connection the server serves at a time is in use; further \
                         clients wait in the listener's queue until one ends (one line \
                         per ten minutes)"
                    );
                }
                tokio::select! {
                    permit = permits.clone().acquire_owned() => match permit {
                        Ok(permit) => permit,
                        Err(_) => return,
                    },
                    _ = &mut shutdown => return,
                }
            }
        };
        let accepted = tokio::select! {
            accepted = listener.accept() => accepted,
            _ = &mut shutdown => return,
        };
        match accepted {
            Ok((stream, addr)) => {
                wait = ACCEPT_RETRY_FIRST;
                let serving = serve(stream, addr);
                tokio::spawn(async move {
                    serving.await;
                    drop(permit);
                });
            }
            Err(error) => {
                drop(permit);
                tracing::debug!(error = %error, "http accept error");
                if let Some(errors) = ACCEPT_ERRORS.record(std::time::Instant::now()) {
                    tracing::warn!(
                        errors,
                        "connections could not be accepted; the server waits before it \
                         accepts again (one line per ten minutes)"
                    );
                }
                tokio::select! {
                    _ = tokio::time::sleep(wait) => {}
                    _ = &mut shutdown => return,
                }
                wait = wait.saturating_mul(2).min(ACCEPT_RETRY_MOST);
            }
        }
    }
}

/// How many connections the server has open at a time, from the number
/// of file descriptors the process can have open (`descriptor_limit`:
/// the soft `RLIMIT_NOFILE`, which the server has raised before
/// ([`raise_descriptor_limit`]), and no more than the kernel lets one
/// process have). What the rest of the process needs is taken off first:
///
/// - `open_now`: what is open when the server starts to accept (standard
///   streams, the listener, the log, what the runtime holds);
/// - three per database connection that is not a request's own
///   (`other_connections`: the pooled ones, and the read-only ones that
///   look device tokens up): the database file, its write-ahead log and
///   its shared-memory file (a pooled connection of `store::pool` and a
///   device lookup initialise no schema, so they open no migration lock
///   file);
/// - `index_files`: the files of the full-text index that are open at
///   once while it is written
///   (`store::tantivy_fts::descriptors_while_writing`);
/// - two for the vector index, which is read and written as a whole.
///
/// What is left is divided by [`DESCRIPTORS_PER_CONNECTION`].
///
/// `None` when the limit leaves nothing: the caller then serves one
/// connection at a time and says so.
pub(crate) fn connection_cap(
    descriptor_limit: u64,
    open_now: u64,
    other_connections: u64,
    index_files: u64,
) -> Option<usize> {
    let reserve = open_now
        .saturating_add(other_connections.saturating_mul(3))
        .saturating_add(index_files)
        .saturating_add(2);
    let connections = descriptor_limit.checked_sub(reserve)? / DESCRIPTORS_PER_CONNECTION;
    if connections == 0 {
        return None;
    }
    Some(
        usize::try_from(connections)
            .unwrap_or(usize::MAX)
            .min(tokio::sync::Semaphore::MAX_PERMITS),
    )
}

/// What one connection is counted for: its socket, and the store of one
/// request that is being handled (a database connection of its own: the
/// database file, its write-ahead log and its shared-memory file). An
/// HTTP/1 connection has one request in flight at a time.
///
/// Not counted:
///
/// - the fourth file a store has open while it is being opened: every
///   open of a file-backed store (`SqliteStore::new`, so
///   `ReinConfig::open_store`) creates and locks `<db>.migrate.lock`
///   (`MigrationLock` in `store/schema.rs`: a blocking `flock` without a
///   timeout) and closes it when the schema check returns. For that time
///   a connection holds five descriptors, not four, and the open waits
///   for whoever holds that lock (another open, for as long as its
///   schema check or migration takes).
/// - the further requests an HTTP/2 connection has in flight at once
///   (hyper's default lets a client open 200 streams; the server speaks
///   HTTP/2 only to a client that starts with it in cleartext, by prior
///   knowledge). Each can hold a store of its own, so a caller whose
///   requests open stores can have more descriptors open than its
///   connection was counted for. Who that is depends on the policy: a
///   device's push does not (one push per device, and the lookups are
///   reserved, see [`connection_cap`]); the owner and a client the owner
///   approved do; under `oauth` so does anyone, on the OAuth endpoints and
///   with a bearer the server has to look up; under `public` every
///   caller.
/// - the sockets to an embedding or LLM provider that a request may use
///   (a recall with a provider configured). The HTTP clients keep those
///   per process, not per request, but nothing here reserves descriptors
///   for them.
pub(crate) const DESCRIPTORS_PER_CONNECTION: u64 = 4;

/// The limits on open file descriptors of this process as the system
/// gives them, soft and hard; `None` when they cannot be read.
#[cfg(unix)]
fn descriptor_rlimit() -> Option<libc::rlimit> {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `getrlimit` writes one `rlimit` through the pointer, which
    // is to a live value of that type.
    let read = unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) };
    (read == 0).then_some(limit)
}

/// One limit of an `rlimit` as a number; `None` when it is "no limit".
#[cfg(unix)]
fn finite(limit: libc::rlim_t) -> Option<u64> {
    // `rlim_t` is not `u64` on every target.
    #[allow(clippy::unnecessary_cast)]
    let number = limit as u64;
    (limit != libc::RLIM_INFINITY).then_some(number)
}

/// The most file descriptors the kernel lets one process have open,
/// whatever its limits say (`kern.maxfilesperproc`); `None` where there is
/// no such number or it cannot be read.
#[cfg(target_vendor = "apple")]
fn descriptors_per_process() -> Option<u64> {
    let mut name = [libc::CTL_KERN, libc::KERN_MAXFILESPERPROC];
    let mut most: libc::c_int = 0;
    let mut size = std::mem::size_of::<libc::c_int>();
    // SAFETY: `name` holds the two integers it is said to hold, `most` is
    // a live `c_int` and `size` its size, which is what this value is
    // read into; nothing is written to the system (no new value).
    let read = unsafe {
        libc::sysctl(
            name.as_mut_ptr(),
            2,
            (&raw mut most).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if read != 0 {
        return None;
    }
    u64::try_from(most).ok().filter(|most| *most > 0)
}

#[cfg_attr(not(unix), allow(dead_code))]
#[cfg(not(target_vendor = "apple"))]
fn descriptors_per_process() -> Option<u64> {
    None
}

/// What to raise the soft limit on open file descriptors to: the hard
/// limit, and no more than the kernel lets one process have open
/// (`per_process`), which is what bounds it where the hard limit is "no
/// limit". `None` for a limit that is "no limit", and when there is
/// nothing to ask for: the soft limit is that high already (it is never
/// lowered), or nothing bounds it.
#[cfg_attr(not(unix), allow(dead_code))]
pub(crate) fn descriptor_limit_to_ask_for(
    soft: Option<u64>,
    hard: Option<u64>,
    per_process: Option<u64>,
) -> Option<u64> {
    let most = match (hard, per_process) {
        (Some(hard), Some(per_process)) => hard.min(per_process),
        (Some(most), None) | (None, Some(most)) => most,
        (None, None) => return None,
    };
    (most > soft?).then_some(most)
}

/// How many file descriptors a process with this soft limit can have
/// open: the limit, and no more than the kernel lets one process have
/// (`per_process`). `None` when nothing bounds it.
#[cfg_attr(not(unix), allow(dead_code))]
pub(crate) fn descriptors_usable(soft: Option<u64>, per_process: Option<u64>) -> Option<u64> {
    match (soft, per_process) {
        (Some(soft), Some(per_process)) => Some(soft.min(per_process)),
        (limit, None) | (None, limit) => limit,
    }
}

/// Raises the soft limit on open file descriptors of this process to what
/// [`descriptor_limit_to_ask_for`] says. A service is often started with a
/// soft limit far below the hard one (256 under launchd). The limit of a
/// process is that of the processes it starts later, too. When the system
/// refuses, the limit stays what it was.
#[cfg(unix)]
pub(crate) fn raise_descriptor_limit() {
    let Some(mut limit) = descriptor_rlimit() else {
        return;
    };
    let Some(ask) = descriptor_limit_to_ask_for(
        finite(limit.rlim_cur),
        finite(limit.rlim_max),
        descriptors_per_process(),
    ) else {
        return;
    };
    // `rlim_t` is not `u64` on every target; what is asked for is no more
    // than the hard limit, which is one.
    #[allow(clippy::unnecessary_cast)]
    {
        limit.rlim_cur = ask as libc::rlim_t;
    }
    // SAFETY: `setrlimit` reads one `rlimit` through the pointer, which is
    // to a live value of that type.
    if unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &limit) } != 0 {
        tracing::debug!("the open-file limit of this process could not be raised; it stays");
    }
}

#[cfg(not(unix))]
pub(crate) fn raise_descriptor_limit() {}

/// How many file descriptors this process can have open
/// ([`descriptors_usable`] of its soft limit); `None` when that cannot be
/// read or nothing bounds it.
#[cfg(unix)]
fn descriptor_limit() -> Option<u64> {
    let limit = descriptor_rlimit()?;
    descriptors_usable(finite(limit.rlim_cur), descriptors_per_process())
}

#[cfg(not(unix))]
fn descriptor_limit() -> Option<u64> {
    None
}

/// How many file descriptors this process has open now; `None` where the
/// system does not list them.
fn open_descriptors() -> Option<u64> {
    let listed = std::fs::read_dir("/dev/fd").ok()?.count();
    // The listing itself held one.
    Some(u64::try_from(listed.saturating_sub(1)).unwrap_or(u64::MAX))
}

/// [`connection_cap`] for this process. Without a limit there is no cap.
/// When the open descriptors cannot be counted, half the limit is taken
/// as in use. When the limit leaves nothing for connections, one is
/// served at a time and a WARN line says so, with the numbers.
fn connection_cap_for() -> usize {
    let Some(limit) = descriptor_limit() else {
        return tokio::sync::Semaphore::MAX_PERMITS;
    };
    let open_now = open_descriptors().unwrap_or(limit / 2);
    let other_connections = crate::store::pool::default_pool_size()
        + crate::store::pool::default_feedback_queue_pool_size()
        + crate::mcp::device_push::MAX_DEVICE_LOOKUPS;
    let index_files = crate::store::tantivy_fts::descriptors_while_writing();
    let cap = connection_cap(
        limit,
        open_now,
        u64::try_from(other_connections).unwrap_or(u64::MAX),
        u64::try_from(index_files).unwrap_or(u64::MAX),
    );
    cap.unwrap_or_else(|| {
        tracing::warn!(
            limit,
            open_now,
            other_connections,
            index_files,
            "the open-file limit of this process leaves no descriptor for connections: one \
             connection is served at a time. Raise the open-file limit of the service"
        );
        1
    })
}

/// How long the HTTP server waits for a client that has connected.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HttpTimeouts {
    /// From the accept to the first complete request head.
    pub first_request: std::time::Duration,
    /// For a request head on an HTTP/1 connection, from when the server
    /// starts to wait for it.
    pub header_read: std::time::Duration,
}

/// The timeouts `run_http` serves with.
///
/// `header_read` also ends an HTTP/1 connection that is kept alive and
/// idle: hyper starts the timer whenever it begins to wait for a request
/// head, the next one included. It is above the 90 seconds after which
/// reqwest, which the device's push uses, drops an idle connection of its
/// pool (its default `pool_idle_timeout`), so that a device does not send
/// a request on a connection the server is just closing. Other clients
/// keep idle connections for other times: a reverse proxy in front needs
/// its upstream idle timeout set below this one (Caddy's default is two
/// minutes), and a client that reuses a connection the server has closed
/// has to send the request again.
pub(crate) const HTTP_TIMEOUTS: HttpTimeouts = HttpTimeouts {
    first_request: std::time::Duration::from_secs(30),
    header_read: std::time::Duration::from_secs(100),
};

/// Passes requests on to `inner` and notes that one has arrived.
struct NotingFirstRequest<S> {
    inner: S,
    arrived: Arc<std::sync::atomic::AtomicBool>,
}

impl<S, R> hyper::service::Service<R> for NotingFirstRequest<S>
where
    S: hyper::service::Service<R>,
{
    type Response = S::Response;
    type Error = S::Error;
    type Future = S::Future;

    fn call(&self, req: R) -> Self::Future {
        self.arrived
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self.inner.call(req)
    }
}

/// Serves one accepted connection, HTTP/1 or HTTP/2, and does not wait
/// for ever for a client that connects and does not send:
///
/// - The connection is closed when no complete request head has arrived
///   `timeouts.first_request` after it was accepted. This also covers the
///   bytes hyper-util reads to tell HTTP/1 from HTTP/2 before either
///   protocol's own handling starts, which have no timeout of their own.
/// - On HTTP/1, hyper's `header_read_timeout` closes it when a request
///   head, the first or a later one, does not arrive within
///   `timeouts.header_read` of the server starting to wait for it. hyper
///   applies that timeout only when the builder has a timer, which is set
///   here (`hyper_util::rt::TokioTimer`); without one the timeout is
///   ignored.
///
/// - On HTTP/2, the server sends a ping when it has received nothing for
///   `timeouts.header_read`, and closes the connection when the ping is
///   not answered within `timeouts.first_request`: a client that is gone,
///   or that stopped reading and writing, does not keep its connection. A
///   client that is there answers pings without its application doing
///   anything, so an HTTP/2 connection that is merely idle stays open for
///   as long as the client keeps it; what bounds those is the number of
///   connections the server has open at a time ([`connection_cap`]). How
///   many requests one HTTP/2 connection has in flight is hyper's default
///   and is not counted there ([`DESCRIPTORS_PER_CONNECTION`]).
///
/// A request whose head has arrived is not timed here: a response may
/// stream for as long as it likes. The body of a request has its own limit
/// (`rest::BODY_READ_TIMEOUT`).
pub(crate) async fn serve_http_connection<I, S, B>(
    stream: I,
    service: S,
    timeouts: HttpTimeouts,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>>
where
    I: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
    S: hyper::service::Service<
            hyper::Request<hyper::body::Incoming>,
            Response = hyper::Response<B>,
        > + Send
        + 'static,
    S::Future: Send + 'static,
    S::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
    B: hyper::body::Body + Send + 'static,
    B::Data: Send,
    B::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
{
    let arrived = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let service = NotingFirstRequest {
        inner: service,
        arrived: arrived.clone(),
    };
    let mut builder =
        hyper_util::server::conn::auto::Builder::new(hyper_util::rt::TokioExecutor::new());
    builder
        .http1()
        .timer(hyper_util::rt::TokioTimer::new())
        .header_read_timeout(timeouts.header_read);
    builder
        .http2()
        .timer(hyper_util::rt::TokioTimer::new())
        .keep_alive_interval(Some(timeouts.header_read))
        .keep_alive_timeout(timeouts.first_request);
    let connection = builder.serve_connection(hyper_util::rt::TokioIo::new(stream), service);
    tokio::pin!(connection);
    tokio::select! {
        served = &mut connection => return served,
        _ = tokio::time::sleep(timeouts.first_request) => {
            if !arrived.load(std::sync::atomic::Ordering::Relaxed) {
                // Dropping the connection closes it.
                return Ok(());
            }
        }
    }
    connection.await
}

/// v0.26.2 default-deny auth gate. Any HTTP request requires bearer-token
/// auth unless one of two narrow exemptions applies:
///
/// 1. `DELETE /api/session` — lets the SPA clear a stale/invalid cookie
///    even when the cookie no longer matches the live token. Without this
///    exemption a browser holding a bad cookie would loop on 401.
/// 2. Any non-`/api/`, non-`/mcp` path when `gui_enabled` is `true` — the
///    SPA must reach `/`, `/index.html`, `/assets/...`, and SPA-fallback
///    routes (e.g. `/synthesis-lab`) to bootstrap and show the
///    token-input dialog.
///
/// All other paths require auth; the previous allowlist (`/api/` || `/mcp`)
/// let `POST /not-mcp` fall through to the MCP service with no token.
#[cfg(test)]
pub(crate) fn http_request_needs_auth(
    method: &hyper::Method,
    path: &str,
    gui_enabled: bool,
) -> bool {
    if method == hyper::Method::DELETE && path == "/api/session" {
        return false;
    }
    if path.starts_with("/api/") || path.starts_with("/mcp") {
        return true;
    }
    // Unknown path: open to the GUI when it's serving (for SPA bootstrap +
    // static assets); otherwise default-deny.
    !gui_enabled
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_call_that_arrived_over_http_does_not_use_the_server_directory() {
        let mut extensions = rmcp::model::Extensions::new();
        assert!(project_from_cwd_for(&extensions));
        // An unrelated extension does not mark the call as HTTP.
        extensions.insert(7u32);
        assert!(project_from_cwd_for(&extensions));
        let (parts, ()) = hyper::http::Request::new(()).into_parts();
        extensions.insert(parts);
        assert!(!project_from_cwd_for(&extensions));
    }

    #[test]
    fn client_label_comes_from_the_initialize_client_name() {
        let info = rmcp::model::ClientInfo::new(
            rmcp::model::ClientCapabilities::default(),
            rmcp::model::Implementation::new("Claude Desktop", "1.0.0"),
        );
        assert_eq!(
            client_label_from_peer(Some(&info)).as_deref(),
            Some("claude-desktop")
        );
        let blank = rmcp::model::ClientInfo::new(
            rmcp::model::ClientCapabilities::default(),
            rmcp::model::Implementation::new("  ", "1.0.0"),
        );
        assert_eq!(client_label_from_peer(Some(&blank)), None);
        assert_eq!(client_label_from_peer(None), None);
    }

    #[test]
    fn constant_time_eq_matches_proxy_digest_style() {
        assert!(constant_time_eq("secret-token", "secret-token"));
        assert!(!constant_time_eq("secret-token", "secret"));
        assert!(!constant_time_eq("secret-token", "secret-token-longer"));
    }

    /// Regression: the warmup ran on tokio's blocking pool, and dropping the
    /// runtime at process exit joins that pool. A SIGINT/SIGTERM during the
    /// side-index rebuild therefore left `rein serve` alive until the rebuild
    /// finished (28 minutes on a 10k-memory database on 2026-10-10), holding
    /// the database and the HTTP port. Shutdown must not wait for warmup.
    #[test]
    fn detached_warmup_does_not_block_runtime_shutdown() {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();
        let started = std::time::Instant::now();
        runtime.block_on(async {
            spawn_detached_warmup(|| std::thread::sleep(std::time::Duration::from_secs(3)));
        });
        drop(runtime);
        assert!(
            started.elapsed() < std::time::Duration::from_secs(2),
            "runtime drop waited for the warmup thread ({:?})",
            started.elapsed()
        );
    }

    #[test]
    fn stdio_startup_warmup_is_disabled_by_default() {
        let config = ReinConfig::default();

        assert!(!should_spawn_background_warmup(
            &config,
            StartupSurface::Stdio
        ));
        assert!(should_spawn_background_warmup(
            &config,
            StartupSurface::Http
        ));
    }

    #[test]
    fn stdio_startup_warmup_is_explicit_opt_in() {
        let mut config = ReinConfig::default();
        config.server.stdio_background_warmup = true;

        assert!(should_spawn_background_warmup(
            &config,
            StartupSurface::Stdio
        ));

        config.server.background_warmup = false;
        assert!(!should_spawn_background_warmup(
            &config,
            StartupSurface::Stdio
        ));
        assert!(!should_spawn_background_warmup(
            &config,
            StartupSurface::Http
        ));
    }

    #[test]
    fn request_auth_accepts_matching_cookie() {
        let mut headers = hyper::HeaderMap::new();
        headers.insert(
            "cookie",
            hyper::header::HeaderValue::from_static("rein_http_token=secret-token"),
        );
        assert!(request_has_valid_http_auth(&headers, "secret-token"));
    }

    #[test]
    fn request_auth_accepts_matching_x_rein_token() {
        let mut headers = hyper::HeaderMap::new();
        headers.insert(
            "x-rein-token",
            hyper::header::HeaderValue::from_static("secret-token"),
        );
        assert!(request_has_valid_http_auth(&headers, "secret-token"));
    }

    #[test]
    fn request_auth_rejects_empty_cookie_value() {
        let mut headers = hyper::HeaderMap::new();
        headers.insert(
            "cookie",
            hyper::header::HeaderValue::from_static("rein_http_token="),
        );
        assert!(!request_has_valid_http_auth(&headers, "secret-token"));
    }

    #[test]
    fn request_auth_rejects_wrong_length_bearer_token() {
        let mut headers = hyper::HeaderMap::new();
        headers.insert(
            "authorization",
            hyper::header::HeaderValue::from_static("Bearer secret-token-longer"),
        );
        assert!(!request_has_valid_http_auth(&headers, "secret-token"));
    }

    #[test]
    fn request_auth_accepts_matching_cookie_when_stale_duplicate_precedes_it() {
        let mut headers = hyper::HeaderMap::new();
        headers.insert(
            hyper::header::COOKIE,
            hyper::header::HeaderValue::from_static(
                "rein_http_token=stale-token; theme=dark; rein_http_token=secret-token",
            ),
        );
        assert!(request_has_valid_http_auth(&headers, "secret-token"));
    }

    // v0.35 Phase 3: `startup_warning_preserves_legacy_loopback_token_trap`
    // was removed alongside the LegacyLoopbackTokenWins variant — the bool
    // it tested no longer exists at runtime, and the load-time migration
    // (`config::migrate_legacy_server_auth`) transforms configs that still
    // carry it into an explicit policy before they reach this code.

    #[test]
    fn startup_warning_reports_explicit_policy_ignoring_token() {
        let mut config = ReinConfig::default();
        config.server.auth = Some(crate::config::AuthPolicyConfig::Public);

        assert_eq!(
            startup_auth_policy_warning(true, &config, crate::auth::AuthPolicy::Public),
            Some(StartupAuthPolicyWarning::ExplicitTokenIgnored)
        );
    }

    // HTTP/2: no Host header, the host is in the URI authority. The OAuth
    // issuer must come from that authority, not the loopback fallback.
    #[test]
    fn oauth_issuer_uses_uri_authority_without_host_header() {
        let mut req = hyper::Request::builder()
            .uri("https://rein.example.com/.well-known/oauth-authorization-server")
            .body(())
            .unwrap();
        assert!(req.headers().get(hyper::header::HOST).is_none());
        fill_host_from_uri_authority(&mut req);
        let config = ReinConfig::default();
        assert_eq!(
            crate::auth::oauth::metadata::issuer_from_request(req.headers(), &config),
            "https://rein.example.com"
        );

        // An existing Host header is left as it is.
        let mut req = hyper::Request::builder()
            .uri("https://other.example.com/x")
            .header(hyper::header::HOST, "rein.example.com")
            .body(())
            .unwrap();
        fill_host_from_uri_authority(&mut req);
        assert_eq!(
            req.headers().get(hyper::header::HOST).unwrap(),
            "rein.example.com"
        );
    }

    #[test]
    fn oauth_unauthorized_response_advertises_protected_resource_metadata() {
        let mut config = ReinConfig::default();
        config.server.public_url = Some("https://rein.example.com".to_string());
        let headers = hyper::HeaderMap::new();

        let response = oauth_unauthorized_response(&headers, &config, "/mcp");

        assert_eq!(response.status(), hyper::StatusCode::UNAUTHORIZED);
        assert_eq!(
            response
                .headers()
                .get(hyper::header::WWW_AUTHENTICATE)
                .and_then(|value| value.to_str().ok()),
            Some("Bearer resource_metadata=\"https://rein.example.com/.well-known/oauth-protected-resource/mcp\"")
        );
        assert_eq!(
            response
                .headers()
                .get("x-source-code")
                .and_then(|value| value.to_str().ok()),
            Some(crate::SOURCE_URL)
        );
        assert_eq!(
            response
                .headers()
                .get("x-license")
                .and_then(|value| value.to_str().ok()),
            Some(crate::LICENSE_SPDX)
        );
    }

    #[test]
    fn oauth_resource_metadata_path_round_trips_mcp_resource() {
        assert_eq!(
            oauth_protected_resource_metadata_path("/mcp"),
            "/.well-known/oauth-protected-resource/mcp"
        );
        assert_eq!(
            oauth_resource_path_from_metadata_path("/.well-known/oauth-protected-resource/mcp"),
            Some("/mcp")
        );
    }

    // v0.26.2: auth-gate path predicate regression tests for the bypass
    // bug where unmatched paths fell through to the MCP service.
    use hyper::Method;

    #[test]
    fn auth_required_for_api_path() {
        assert!(http_request_needs_auth(&Method::GET, "/api/foo", false));
        assert!(http_request_needs_auth(&Method::GET, "/api/foo", true));
    }

    #[test]
    fn auth_required_for_mcp_path() {
        assert!(http_request_needs_auth(&Method::POST, "/mcp", false));
        assert!(http_request_needs_auth(&Method::POST, "/mcp", true));
        assert!(http_request_needs_auth(&Method::POST, "/mcp/init", false));
    }

    #[test]
    fn auth_required_for_unknown_path_when_gui_disabled() {
        // The bypass: previously `POST /not-mcp` skipped auth and dispatched
        // to MCP svc.handle. Default-deny closes that hole.
        assert!(http_request_needs_auth(&Method::POST, "/not-mcp", false));
        assert!(http_request_needs_auth(&Method::GET, "/", false));
        assert!(http_request_needs_auth(&Method::GET, "/index.html", false));
    }

    #[test]
    fn auth_skipped_for_unknown_path_when_gui_enabled() {
        // GUI mode: SPA boots from `/`, asset paths under `/assets/...`,
        // SPA fallback to index.html for any client-side route.
        assert!(!http_request_needs_auth(&Method::GET, "/", true));
        assert!(!http_request_needs_auth(&Method::GET, "/index.html", true));
        assert!(!http_request_needs_auth(
            &Method::GET,
            "/assets/app.js",
            true
        ));
        assert!(!http_request_needs_auth(
            &Method::GET,
            "/synthesis-lab",
            true
        ));
    }

    #[test]
    fn auth_skipped_for_delete_api_session() {
        assert!(!http_request_needs_auth(
            &Method::DELETE,
            "/api/session",
            false
        ));
        assert!(!http_request_needs_auth(
            &Method::DELETE,
            "/api/session",
            true
        ));
    }

    #[test]
    fn auth_required_for_other_session_methods() {
        assert!(http_request_needs_auth(
            &Method::POST,
            "/api/session",
            false
        ));
        assert!(http_request_needs_auth(&Method::GET, "/api/session", true));
    }

    #[test]
    fn loopback_host_guard_rejects_dns_rebinding_host() {
        let mut headers = hyper::HeaderMap::new();
        headers.insert(
            hyper::header::HOST,
            hyper::header::HeaderValue::from_static("attacker.example:8691"),
        );

        assert!(matches!(
            validate_http_request_host(&headers, &hyper::Uri::from_static("/"), "127.0.0.1", None),
            Err(HttpGuardRejection::Forbidden(_))
        ));
    }

    #[test]
    fn host_guard_reads_the_uri_authority_when_there_is_no_host_header() {
        let headers = hyper::HeaderMap::new();
        let loopback = hyper::Uri::from_static("http://127.0.0.1:8691/api/health");
        let host = validate_http_request_host(&headers, &loopback, "127.0.0.1", None)
            .expect("an authority naming the bind host passes");
        assert_eq!(host.host, "127.0.0.1");
        assert_eq!(host.port, Some(8691));

        let other = hyper::Uri::from_static("http://attacker.example:8691/api/health");
        assert!(matches!(
            validate_http_request_host(&headers, &other, "127.0.0.1", None),
            Err(HttpGuardRejection::Forbidden(_))
        ));

        let no_authority = hyper::Uri::from_static("/api/health");
        assert!(matches!(
            validate_http_request_host(&headers, &no_authority, "127.0.0.1", None),
            Err(HttpGuardRejection::BadRequest(_))
        ));
    }

    #[test]
    fn host_guard_prefers_the_host_header_over_the_uri_authority() {
        let mut headers = hyper::HeaderMap::new();
        headers.insert(
            hyper::header::HOST,
            hyper::header::HeaderValue::from_static("attacker.example:8691"),
        );
        let loopback = hyper::Uri::from_static("http://127.0.0.1:8691/");
        assert!(matches!(
            validate_http_request_host(&headers, &loopback, "127.0.0.1", None),
            Err(HttpGuardRejection::Forbidden(_))
        ));
    }

    #[test]
    fn host_guard_allows_loopback_and_specific_bind_hosts() {
        for host in ["localhost:8691", "127.0.0.1:8691", "[::1]:8691"] {
            let mut headers = hyper::HeaderMap::new();
            headers.insert(
                hyper::header::HOST,
                hyper::header::HeaderValue::from_str(host).unwrap(),
            );
            assert!(
                validate_http_request_host(
                    &headers,
                    &hyper::Uri::from_static("/"),
                    "127.0.0.1",
                    None
                )
                .is_ok(),
                "{host} should be accepted"
            );
        }

        let mut headers = hyper::HeaderMap::new();
        headers.insert(
            hyper::header::HOST,
            hyper::header::HeaderValue::from_static("192.0.2.10:8691"),
        );
        assert!(validate_http_request_host(
            &headers,
            &hyper::Uri::from_static("/"),
            "192.0.2.10",
            None
        )
        .is_ok());
    }

    #[test]
    fn direct_loopback_auth_rejects_loopback_host_when_external_host_is_configured() {
        let allowed = vec!["rein.example.com".to_string()];
        let request_host = parse_allowed_http_authority("127.0.0.1:8680").unwrap();
        let headers = hyper::HeaderMap::new();

        assert!(
            !request_is_direct_loopback_client(
                true,
                Some(&request_host),
                Some(&allowed),
                None,
                &headers,
            ),
            "loopback_only must not grant a proxied public deployment just because the proxy rewrote Host to loopback"
        );
    }

    fn forwarding_headers(pairs: &[(&'static str, &'static str)]) -> hyper::HeaderMap {
        let mut headers = hyper::HeaderMap::new();
        for (name, value) in pairs {
            headers.append(*name, hyper::header::HeaderValue::from_static(value));
        }
        headers
    }

    #[test]
    fn registration_rate_limit_key_uses_forwarded_address_behind_loopback_proxy() {
        let loopback: std::net::IpAddr = "127.0.0.1".parse().unwrap();
        let headers = forwarding_headers(&[("x-forwarded-for", "203.0.113.10")]);
        assert_eq!(
            registration_rate_limit_key(loopback, &headers),
            "203.0.113.10"
        );

        // Entries before the last one are supplied by the caller; the proxy
        // appends the address it saw.
        let headers = forwarding_headers(&[("x-forwarded-for", "198.51.100.1, 203.0.113.11:4711")]);
        assert_eq!(
            registration_rate_limit_key(loopback, &headers),
            "203.0.113.11"
        );

        let headers = forwarding_headers(&[(
            "forwarded",
            "for=198.51.100.1, for=\"[2001:db8::1]:4711\";proto=https",
        )]);
        assert_eq!(
            registration_rate_limit_key("::1".parse().unwrap(), &headers),
            "2001:db8::1"
        );
    }

    #[test]
    fn registration_rate_limit_key_ignores_forwarding_headers_from_remote_peer() {
        let remote: std::net::IpAddr = "198.51.100.7".parse().unwrap();
        let headers = forwarding_headers(&[
            ("x-forwarded-for", "203.0.113.10"),
            ("forwarded", "for=203.0.113.10"),
        ]);
        assert_eq!(
            registration_rate_limit_key(remote, &headers),
            "198.51.100.7"
        );
    }

    #[test]
    fn registration_rate_limit_key_falls_back_to_peer_on_malformed_or_absent_header() {
        let loopback: std::net::IpAddr = "127.0.0.1".parse().unwrap();
        for headers in [
            hyper::HeaderMap::new(),
            forwarding_headers(&[("x-forwarded-for", "not-an-address")]),
            forwarding_headers(&[("x-forwarded-for", "203.0.113.10, unknown")]),
            forwarding_headers(&[("x-forwarded-for", "")]),
            forwarding_headers(&[("forwarded", "for=_hidden;proto=https")]),
            forwarding_headers(&[("forwarded", "proto=https")]),
        ] {
            assert_eq!(
                registration_rate_limit_key(loopback, &headers),
                "127.0.0.1",
                "{headers:?}"
            );
        }
    }

    #[test]
    fn direct_loopback_auth_rejects_forwarded_loopback_requests() {
        let request_host = parse_allowed_http_authority("localhost:8680").unwrap();
        let mut headers = hyper::HeaderMap::new();
        headers.insert(
            "x-forwarded-for",
            hyper::header::HeaderValue::from_static("203.0.113.10"),
        );

        assert!(
            !request_is_direct_loopback_client(true, Some(&request_host), None, None, &headers),
            "forwarded requests are proxy traffic even when the upstream peer and Host are loopback"
        );
    }

    #[test]
    fn direct_loopback_auth_allows_plain_local_loopback_requests() {
        let request_host = parse_allowed_http_authority("localhost:8680").unwrap();
        let headers = hyper::HeaderMap::new();

        assert!(request_is_direct_loopback_client(
            true,
            Some(&request_host),
            None,
            None,
            &headers,
        ));
    }

    #[test]
    fn host_guard_honors_explicit_allowed_hosts_on_wildcard_bind() {
        let allowed: Vec<String> = vec!["rein.internal".to_string()];
        let mut headers = hyper::HeaderMap::new();
        headers.insert(
            hyper::header::HOST,
            hyper::header::HeaderValue::from_static("rein.internal:8691"),
        );
        assert!(
            validate_http_request_host(
                &headers,
                &hyper::Uri::from_static("/"),
                "0.0.0.0",
                Some(&allowed)
            )
            .is_ok(),
            "explicit allowed_hosts entry must be accepted on wildcard bind"
        );

        let mut headers = hyper::HeaderMap::new();
        headers.insert(
            hyper::header::HOST,
            hyper::header::HeaderValue::from_static("attacker.example:8691"),
        );
        assert!(
            matches!(
                validate_http_request_host(
                    &headers,
                    &hyper::Uri::from_static("/"),
                    "0.0.0.0",
                    Some(&allowed)
                ),
                Err(HttpGuardRejection::Forbidden(_))
            ),
            "host outside allowed_hosts must still be rejected on wildcard bind"
        );
    }

    #[test]
    fn host_guard_enabled_when_allowed_hosts_set_even_for_wildcard_bind() {
        let allowed: Vec<String> = vec!["rein.internal".to_string()];
        // Wildcard bind alone disables the guard (legacy v0.26.x behavior),
        // but an explicit allow-list re-enables it (v0.27.3 F5/C3).
        assert!(!http_host_guard_enabled("0.0.0.0", None));
        assert!(http_host_guard_enabled("0.0.0.0", Some(&allowed)));
        // Empty allow-list is treated the same as None.
        let empty: Vec<String> = Vec::new();
        assert!(!http_host_guard_enabled("0.0.0.0", Some(&empty)));
    }

    #[test]
    fn c3_wildcard_bind_without_allowlist_is_refused() {
        // Wildcard binds with no allowlist trip the startup refusal.
        for wildcard in ["0.0.0.0", "::", "*", ""] {
            assert!(
                wildcard_bind_requires_allowlist(wildcard, None),
                "{wildcard} should require an explicit allowlist"
            );
            let empty: Vec<String> = Vec::new();
            assert!(
                wildcard_bind_requires_allowlist(wildcard, Some(&empty)),
                "{wildcard} with empty allowlist should still refuse"
            );
        }

        // Wildcard with an explicit allowlist is permitted.
        let allowed: Vec<String> = vec!["rein.internal".to_string()];
        for wildcard in ["0.0.0.0", "::"] {
            assert!(
                !wildcard_bind_requires_allowlist(wildcard, Some(&allowed)),
                "{wildcard} with allowlist should be allowed"
            );
        }

        // Specific binds never trigger the refusal.
        for specific in ["127.0.0.1", "::1", "localhost", "192.0.2.10"] {
            assert!(
                !wildcard_bind_requires_allowlist(specific, None),
                "{specific} is specific; refusal should not apply"
            );
        }
    }

    #[test]
    fn oauth_policy_requires_wildcard_allowlist() {
        assert!(auth_policy_requires_wildcard_allowlist(
            crate::auth::AuthPolicy::OAuth
        ));
        assert!(auth_policy_requires_wildcard_allowlist(
            crate::auth::AuthPolicy::Public
        ));
        assert!(auth_policy_requires_wildcard_allowlist(
            crate::auth::AuthPolicy::LoopbackOnly
        ));
        assert!(!auth_policy_requires_wildcard_allowlist(
            crate::auth::AuthPolicy::BearerRequired
        ));
    }

    #[test]
    fn c1_default_loopback_is_authenticated() {
        // v0.27.3 F5/C1 (revised v0.35 Phase 3): fresh ServerConfig must
        // default to no explicit policy (operator must choose at config
        // time), and ProxyConfig must default to authenticated mode. The
        // legacy `allow_unauthenticated_loopback` bool on ServerConfig was
        // removed entirely in v0.35.0 — its assertion is gone with it.
        let server = crate::config::ServerConfig::default();
        assert!(
            server.auth.is_none(),
            "ServerConfig::default().auth must be None — operators choose at config time"
        );
        // v1.2 Phase 3: the legacy proxy bool was removed too; default-deny
        // is now expressed as `auth = None` (no policy → token required).
        let proxy = crate::config::ProxyConfig::default();
        assert!(
            proxy.auth.is_none(),
            "ProxyConfig::default().auth must be None — default-deny until operators choose"
        );
        // C3 sibling: allowed_hosts defaults to None so wildcard binds
        // hit the startup refusal until operators opt in.
        assert!(
            server.allowed_hosts.is_none(),
            "ServerConfig::default().allowed_hosts must be None"
        );
    }

    #[test]
    fn browser_mutating_surface_guard_rejects_cross_site_origin() {
        let mut headers = hyper::HeaderMap::new();
        headers.insert(
            hyper::header::HOST,
            hyper::header::HeaderValue::from_static("localhost:8691"),
        );
        headers.insert(
            hyper::header::ORIGIN,
            hyper::header::HeaderValue::from_static("http://attacker.example"),
        );
        headers.insert(
            "sec-fetch-site",
            hyper::header::HeaderValue::from_static("cross-site"),
        );
        let host =
            validate_http_request_host(&headers, &hyper::Uri::from_static("/"), "127.0.0.1", None)
                .unwrap();

        assert!(matches!(
            validate_browser_mutation_guard(&Method::POST, "/api/memories", &headers, &host),
            Err(HttpGuardRejection::Forbidden(_))
        ));
        assert!(matches!(
            validate_browser_mutation_guard(&Method::POST, "/mcp", &headers, &host),
            Err(HttpGuardRejection::Forbidden(_))
        ));
    }

    #[test]
    fn browser_mutating_surface_guard_allows_same_origin_and_native_clients() {
        let mut same_origin = hyper::HeaderMap::new();
        same_origin.insert(
            hyper::header::HOST,
            hyper::header::HeaderValue::from_static("localhost:8691"),
        );
        same_origin.insert(
            hyper::header::ORIGIN,
            hyper::header::HeaderValue::from_static("http://localhost:8691"),
        );
        same_origin.insert(
            "sec-fetch-site",
            hyper::header::HeaderValue::from_static("same-origin"),
        );
        let host = validate_http_request_host(
            &same_origin,
            &hyper::Uri::from_static("/"),
            "127.0.0.1",
            None,
        )
        .unwrap();
        assert!(validate_browser_mutation_guard(
            &Method::POST,
            "/api/memories",
            &same_origin,
            &host
        )
        .is_ok());
        assert!(
            validate_browser_mutation_guard(&Method::POST, "/mcp", &same_origin, &host).is_ok()
        );

        let mut native = hyper::HeaderMap::new();
        native.insert(
            hyper::header::HOST,
            hyper::header::HeaderValue::from_static("localhost:8691"),
        );
        let host =
            validate_http_request_host(&native, &hyper::Uri::from_static("/"), "127.0.0.1", None)
                .unwrap();
        assert!(
            validate_browser_mutation_guard(&Method::POST, "/api/memories", &native, &host).is_ok()
        );
        assert!(validate_browser_mutation_guard(&Method::POST, "/mcp", &native, &host).is_ok());
    }

    #[test]
    fn browser_mutating_surface_guard_allows_https_same_origin() {
        let mut headers = hyper::HeaderMap::new();
        headers.insert(
            hyper::header::HOST,
            hyper::header::HeaderValue::from_static("rein.example.com"),
        );
        headers.insert(
            hyper::header::ORIGIN,
            hyper::header::HeaderValue::from_static("https://rein.example.com"),
        );
        headers.insert(
            "sec-fetch-site",
            hyper::header::HeaderValue::from_static("same-origin"),
        );
        let allowed = vec!["rein.example.com".to_string()];
        let host = validate_http_request_host(
            &headers,
            &hyper::Uri::from_static("/"),
            "127.0.0.1",
            Some(&allowed),
        )
        .unwrap();

        assert!(validate_browser_mutation_guard(&Method::POST, "/mcp", &headers, &host).is_ok());

        headers.insert(
            hyper::header::ORIGIN,
            hyper::header::HeaderValue::from_static("https://attacker.example"),
        );
        assert!(matches!(
            validate_browser_mutation_guard(&Method::POST, "/mcp", &headers, &host),
            Err(HttpGuardRejection::Forbidden(_))
        ));
    }

    #[test]
    fn public_mcp_mutation_detector_flags_mutating_tools_only() {
        let store_call = br#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"rein_store","arguments":{"content":"x"}}}"#;
        assert_eq!(
            mcp_body_mutating_tool_name(store_call).as_deref(),
            Some("rein_store")
        );

        let recall_call = br#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"rein_recall","arguments":{"query":"x"}}}"#;
        assert_eq!(mcp_body_mutating_tool_name(recall_call), None);

        let batch = br#"[{"jsonrpc":"2.0","id":1,"method":"tools/list"},{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"rein_forget","arguments":{"id":"1"}}}]"#;
        assert_eq!(
            mcp_body_mutating_tool_name(batch).as_deref(),
            Some("rein_forget")
        );
    }

    #[tokio::test]
    async fn mcp_body_cap_rejects_chunked_body_without_content_length() {
        use http_body_util::StreamBody;
        use hyper::body::Frame;

        let first_chunk = bytes::Bytes::from(vec![b'a'; 1024 * 1024]);
        let chunks = tokio_stream::iter(vec![
            Ok::<_, std::convert::Infallible>(Frame::data(first_chunk)),
            Ok(Frame::data(bytes::Bytes::from_static(b"x"))),
        ]);
        let body = StreamBody::new(chunks);
        let response = collect_mcp_request_body_capped(body).await.unwrap_err();

        assert_eq!(response.status(), hyper::StatusCode::PAYLOAD_TOO_LARGE);
    }

    /// F2 (post-v0.30.1): the `/mcp` body-collect rejection must surface
    /// as a JSON-RPC 2.0 error envelope so claude.ai's UI can show the
    /// real reason. The status-only assertion in
    /// `mcp_body_cap_rejects_chunked_body_without_content_length` covers
    /// the underlying helper; this test pins the wrapper's body shape +
    /// Content-Type so a future refactor that drops the envelope wrap
    /// can't slip through unnoticed.
    #[tokio::test]
    async fn mcp_body_cap_oversize_wraps_in_jsonrpc_envelope() {
        use http_body_util::StreamBody;
        use hyper::body::Frame;

        let first_chunk = bytes::Bytes::from(vec![b'a'; 1024 * 1024]);
        let chunks = tokio_stream::iter(vec![
            Ok::<_, std::convert::Infallible>(Frame::data(first_chunk)),
            Ok(Frame::data(bytes::Bytes::from_static(b"x"))),
        ]);
        let body = StreamBody::new(chunks);
        let response = collect_mcp_body_or_jsonrpc(body).await.unwrap_err();

        assert_eq!(response.status(), hyper::StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(
            response
                .headers()
                .get(hyper::header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok()),
            Some("application/json"),
        );

        let body_bytes = http_body_util::BodyExt::collect(response.into_body())
            .await
            .expect("collect envelope body")
            .to_bytes();
        let parsed: serde_json::Value =
            serde_json::from_slice(&body_bytes).expect("envelope must be JSON");
        assert_eq!(parsed["jsonrpc"], serde_json::Value::String("2.0".into()));
        assert_eq!(parsed["id"], serde_json::Value::Null);
        let error = &parsed["error"];
        assert!(error.is_object(), "envelope must carry an error object");
        assert_eq!(error["code"], serde_json::json!(-32600));
        assert!(
            error["message"].as_str().is_some_and(|msg| !msg.is_empty()),
            "envelope error.message must be a non-empty string",
        );
    }

    /// A `/mcp` body that does not arrive in time is answered 408 in the
    /// same envelope, with a message that says so and not that the body
    /// could not be read.
    #[tokio::test]
    async fn mcp_body_that_does_not_arrive_in_time_is_a_408_that_says_so() {
        struct NeverArrives;
        impl hyper::body::Body for NeverArrives {
            type Data = bytes::Bytes;
            type Error = std::convert::Infallible;
            fn poll_frame(
                self: std::pin::Pin<&mut Self>,
                _cx: &mut std::task::Context<'_>,
            ) -> std::task::Poll<Option<Result<hyper::body::Frame<bytes::Bytes>, Self::Error>>>
            {
                std::task::Poll::Pending
            }
        }
        let response =
            collect_mcp_body_or_jsonrpc_within(NeverArrives, std::time::Duration::from_millis(50))
                .await
                .unwrap_err();
        assert_eq!(response.status(), hyper::StatusCode::REQUEST_TIMEOUT);
        let body_bytes = http_body_util::BodyExt::collect(response.into_body())
            .await
            .expect("collect envelope body")
            .to_bytes();
        let parsed: serde_json::Value =
            serde_json::from_slice(&body_bytes).expect("envelope must be JSON");
        assert_eq!(parsed["jsonrpc"], serde_json::Value::String("2.0".into()));
        assert_eq!(parsed["error"]["code"], serde_json::json!(-32600));
        assert_eq!(
            parsed["error"]["message"],
            serde_json::json!("the /mcp request body did not arrive in time")
        );
    }

    /// Companion to the oversize test: the transport-read-error path
    /// (`collect_body_capped` returns 400 BAD_REQUEST when the body
    /// frame stream surfaces an error) must also produce a JSON-RPC
    /// envelope. Both flavors of `Err` are now wrapped.
    #[tokio::test]
    async fn mcp_body_cap_read_error_wraps_in_jsonrpc_envelope() {
        use http_body_util::StreamBody;
        use hyper::body::Frame;

        #[derive(Debug)]
        struct StreamError;
        impl std::fmt::Display for StreamError {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "simulated transport failure")
            }
        }
        impl std::error::Error for StreamError {}

        let chunks = tokio_stream::iter(vec![
            Ok::<_, StreamError>(Frame::data(bytes::Bytes::from_static(b"partial"))),
            Err(StreamError),
        ]);
        let body = StreamBody::new(chunks);
        let response = collect_mcp_body_or_jsonrpc(body).await.unwrap_err();

        assert_eq!(response.status(), hyper::StatusCode::BAD_REQUEST);
        assert_eq!(
            response
                .headers()
                .get(hyper::header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok()),
            Some("application/json"),
        );
        let body_bytes = http_body_util::BodyExt::collect(response.into_body())
            .await
            .expect("collect envelope body")
            .to_bytes();
        let parsed: serde_json::Value =
            serde_json::from_slice(&body_bytes).expect("envelope must be JSON");
        assert_eq!(parsed["jsonrpc"], serde_json::Value::String("2.0".into()));
        assert_eq!(parsed["id"], serde_json::Value::Null);
        assert_eq!(parsed["error"]["code"], serde_json::json!(-32600));
    }

    /// v1.0 MCP API-surface freeze: the set of tools and each tool's argument
    /// surface (sorted top-level property names + required fields) is pinned.
    /// Adding/removing a tool, or changing a tool's args, breaks this —
    /// enforcing the 1.0 contract that the MCP tool surface is stable. Update
    /// `GOLDEN` only with an intentional, documented API change.
    /// Every MCP client re-encodes `inputSchema` into its own LLM
    /// function-calling format, and the common subset is small (see
    /// `ops::mcp_schema`). This walks what `list_tools` actually hands to
    /// clients and rejects any construct outside that subset, so a new
    /// `#[op]` cannot silently ship a schema that one client flattens into
    /// "all params undeclared" (the 2026-10-13 `rein_feedback` failure).
    #[test]
    fn mcp_tool_schemas_are_portable_across_clients() {
        const FORBIDDEN_ANYWHERE: &[&str] = &[
            "$ref",
            "$defs",
            "definitions",
            "$schema",
            "$dynamicRef",
            "$dynamicAnchor",
            "format",
            "const",
            "oneOf",
            "allOf",
            "not",
            "if",
            "then",
            "else",
            "dependentSchemas",
            "dependentRequired",
            "unevaluatedProperties",
            "unevaluatedItems",
        ];
        // Only schema-bearing keywords are traversed, mirroring
        // `ops::mcp_schema::make_portable`: members of `enum` / `default` /
        // `examples` and vendor annotations are data, not schemas.
        const SCHEMA_MAPS: &[&str] = &["properties", "patternProperties"];
        const SCHEMA_SINGLE: &[&str] =
            &["items", "additionalProperties", "propertyNames", "contains"];
        const SCHEMA_LISTS: &[&str] = &["anyOf", "oneOf", "allOf", "prefixItems"];

        /// `[x, "null"]` is the one type-array form every client handles
        /// (Gemini CLI rewrites it to `nullable: true`).
        fn is_nullable_pair(t: &serde_json::Value) -> bool {
            t.as_array()
                .map(|a| a.len() == 2 && a[0].is_string() && a[1] == "null")
                .unwrap_or(false)
        }

        fn walk(v: &serde_json::Value, path: &str, problems: &mut Vec<String>) {
            let Some(obj) = v.as_object() else {
                return;
            };
            for key in FORBIDDEN_ANYWHERE {
                if obj.contains_key(*key) {
                    problems.push(format!("{path}: forbidden key `{key}`"));
                }
            }
            if let Some(t) = obj.get("type") {
                if t.is_array() && !is_nullable_pair(t) {
                    problems.push(format!(
                        "{path}: `type` array is not the `[x, \"null\"]` form: {t}"
                    ));
                }
            }
            for key in SCHEMA_MAPS {
                if let Some(props) = obj.get(*key).and_then(|c| c.as_object()) {
                    for (name, prop) in props {
                        let has_shape = prop.get("type").is_some()
                            || prop.get("enum").is_some()
                            || prop.get("anyOf").is_some();
                        if !has_shape {
                            problems.push(format!(
                                "{path}/{key}/{name}: property has no type/enum/anyOf ({prop})"
                            ));
                        }
                        walk(prop, &format!("{path}/{key}/{name}"), problems);
                    }
                }
            }
            for key in SCHEMA_SINGLE {
                if let Some(child) = obj.get(*key) {
                    if child.is_object() {
                        walk(child, &format!("{path}/{key}"), problems);
                    }
                }
            }
            for key in SCHEMA_LISTS {
                if let Some(items) = obj.get(*key).and_then(|c| c.as_array()) {
                    for (i, item) in items.iter().enumerate() {
                        walk(item, &format!("{path}/{key}[{i}]"), problems);
                    }
                }
            }
        }

        let mut problems = Vec::new();
        for entry in inventory::iter::<crate::ops::OpsMcpEntry>() {
            let tool = inventory_entry_to_tool(entry);
            let schema = serde_json::Value::Object((*tool.input_schema).clone());
            let root = schema.as_object().expect("tool schema is an object");
            if root.get("type") != Some(&serde_json::Value::String("object".into())) {
                problems.push(format!("{}: root `type` is not \"object\"", entry.mcp_name));
            }
            if !root
                .get("properties")
                .map(|p| p.is_object())
                .unwrap_or(false)
            {
                problems.push(format!(
                    "{}: root has no `properties` object",
                    entry.mcp_name
                ));
            }
            if root.contains_key("anyOf") {
                problems.push(format!(
                    "{}: root `anyOf` (clients flatten it)",
                    entry.mcp_name
                ));
            }
            walk(&schema, entry.mcp_name, &mut problems);
        }
        assert!(
            problems.is_empty(),
            "non-portable MCP tool schemas:\n{}",
            problems.join("\n")
        );
    }

    /// Receive-side counterpart of the portability lint, through the real
    /// dispatch path: the exact payload Claude Code shipped on 2026-10-13
    /// (array + boolean as JSON strings) must get past deserialization and
    /// reach the handler. The temp store holds no such memory, so the
    /// handler's own "not found" is the expected outcome; a serde error
    /// would mean the repair path was bypassed.
    #[tokio::test]
    async fn dispatch_repairs_string_encoded_args_before_the_handler_runs() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let mut config = crate::config::ReinConfig::default();
        config.database.path = tmp
            .path()
            .join("memories.db")
            .to_string_lossy()
            .into_owned();
        let server = ReinServer::new(config);
        let result = server
            .dispatch_inventory(
                "rein_feedback",
                serde_json::json!({
                    "kind": "access",
                    "request_id": "01M4T949ANF943BVQ8GW6T2M0M",
                    "memory_ids": "[\"01KR0S0GGBJ18AF0138VKPWEJ9\"]",
                    "helpful": "true",
                    "query": "rein_feedback MCP schema"
                }),
            )
            .await
            .expect("rein_feedback registered");
        let err = result.expect_err("memory does not exist in the temp store");
        assert!(
            err.contains("not found"),
            "handler must run and reject the id: {err}"
        );
        assert!(
            !err.contains("serialization error"),
            "payload must be repaired before deserialization: {err}"
        );
    }

    // ── invoke_with_arg_repair policy, with fake inventory entries ────────

    fn repair_fake_schema() -> schemars::Schema {
        let v = serde_json::json!({
            "type": "object",
            "properties": {
                "helpful": {"type": ["boolean", "null"]},
                "topics": {"type": ["array", "null"], "items": {"type": "string"}}
            }
        });
        schemars::Schema::from(v.as_object().cloned().expect("object"))
    }

    static STRICT_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static NOT_FOUND_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    type InvokeFuture = std::pin::Pin<
        Box<dyn std::future::Future<Output = crate::types::ReinResult<String>> + Send>,
    >;

    /// Rejects a string-typed `helpful` the way a derived Deserialize would.
    fn strict_invoke(
        _runtime: std::sync::Arc<crate::ops::OpsRuntime>,
        args: serde_json::Value,
    ) -> InvokeFuture {
        STRICT_CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Box::pin(async move {
            if args.get("helpful").map(|v| v.is_string()).unwrap_or(false) {
                let e = serde_json::from_value::<bool>(args["helpful"].clone())
                    .expect_err("string is not a bool");
                return Err(crate::types::ReinError::Serialization(e));
            }
            Ok(args.to_string())
        })
    }

    /// Accepts anything, like an op whose custom deserializer takes a
    /// comma-separated string as well as an array.
    fn lenient_invoke(
        _runtime: std::sync::Arc<crate::ops::OpsRuntime>,
        args: serde_json::Value,
    ) -> InvokeFuture {
        Box::pin(async move { Ok(args.to_string()) })
    }

    fn not_found_invoke(
        _runtime: std::sync::Arc<crate::ops::OpsRuntime>,
        _args: serde_json::Value,
    ) -> InvokeFuture {
        NOT_FOUND_CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Box::pin(async move { Err(crate::types::ReinError::NotFound("memory x".into())) })
    }

    fn fake_entry(
        invoke: fn(std::sync::Arc<crate::ops::OpsRuntime>, serde_json::Value) -> InvokeFuture,
    ) -> crate::ops::OpsMcpEntry {
        crate::ops::OpsMcpEntry {
            op_name: "fake",
            mcp_name: "rein_fake",
            description: "fake op for repair-policy tests",
            mutating: false,
            input_schema: repair_fake_schema,
            invoke,
        }
    }

    fn fake_runtime() -> std::sync::Arc<crate::ops::OpsRuntime> {
        std::sync::Arc::new(crate::ops::OpsRuntime::for_mcp(std::sync::Arc::new(
            crate::config::ReinConfig::default(),
        )))
    }

    #[tokio::test]
    async fn repair_retries_once_after_a_deserialization_error() {
        let entry = fake_entry(strict_invoke);
        let before = STRICT_CALLS.load(std::sync::atomic::Ordering::SeqCst);
        let out = invoke_with_arg_repair(
            &entry,
            fake_runtime(),
            serde_json::json!({"helpful": "true", "topics": ["a"]}),
        )
        .await
        .expect("repaired payload is accepted on retry");
        let echoed: serde_json::Value = serde_json::from_str(&out).expect("echo is JSON");
        assert_eq!(echoed["helpful"], serde_json::json!(true));
        assert_eq!(
            STRICT_CALLS.load(std::sync::atomic::Ordering::SeqCst) - before,
            2,
            "original attempt + one retry"
        );
    }

    #[tokio::test]
    async fn repair_never_rewrites_a_payload_the_op_accepts() {
        // `topics` is declared as an array, but this op also accepts a
        // string. A string that happens to parse as JSON must reach the op
        // untouched: decoding it would change which topic is selected.
        let entry = fake_entry(lenient_invoke);
        let out = invoke_with_arg_repair(
            &entry,
            fake_runtime(),
            serde_json::json!({"topics": "[\"alpha\"]", "helpful": "true"}),
        )
        .await
        .expect("op accepts the payload as sent");
        let echoed: serde_json::Value = serde_json::from_str(&out).expect("echo is JSON");
        assert_eq!(echoed["topics"], serde_json::json!("[\"alpha\"]"));
        assert_eq!(echoed["helpful"], serde_json::json!("true"));
    }

    #[tokio::test]
    async fn repair_does_not_retry_on_other_errors() {
        let entry = fake_entry(not_found_invoke);
        let before = NOT_FOUND_CALLS.load(std::sync::atomic::Ordering::SeqCst);
        let err = invoke_with_arg_repair(
            &entry,
            fake_runtime(),
            serde_json::json!({"helpful": "true"}),
        )
        .await
        .expect_err("not-found propagates");
        assert!(matches!(err, crate::types::ReinError::NotFound(_)), "{err}");
        assert_eq!(
            NOT_FOUND_CALLS.load(std::sync::atomic::Ordering::SeqCst) - before,
            1,
            "a non-deserialization error must not trigger a retry"
        );
    }

    #[test]
    fn mcp_tool_arg_surface_is_frozen() {
        let mut lines: Vec<String> = inventory::iter::<crate::ops::OpsMcpEntry>()
            .map(|e| {
                let schema: serde_json::Value = (e.input_schema)().into();
                let props = schema
                    .get("properties")
                    .and_then(|p| p.as_object())
                    .map(|m| {
                        let mut k: Vec<String> = m.keys().cloned().collect();
                        k.sort();
                        k.join(",")
                    })
                    .unwrap_or_default();
                let required = schema
                    .get("required")
                    .and_then(|r| r.as_array())
                    .map(|a| {
                        let mut v: Vec<String> = a
                            .iter()
                            .filter_map(|x| x.as_str().map(String::from))
                            .collect();
                        v.sort();
                        v.join(",")
                    })
                    .unwrap_or_default();
                format!("{}: props[{props}] req[{required}]", e.mcp_name)
            })
            .collect();
        lines.sort();
        let snapshot = lines.join("\n");
        // Frozen at v1.0 (2026-05-30). Update ONLY with an intentional API change.
        //
        // 2026-10-13 (v1.4.2): `rein_feedback` moved from a root `oneOf`
        // (which every MCP client flattened to zero declared params) to a
        // flat object listing both variants' fields; `kind` selects the
        // variant and nothing is `required` at the root. Wire payloads are
        // unchanged — only the advertised schema moved.
        const GOLDEN: &str = "\
rein_adaptive_status: props[] req[]
rein_archive_summary_refresh: props[force,memory_id] req[memory_id]
rein_ars_acceleration_gate: props[] req[]
rein_canonicals: props[limit] req[]
rein_cleanup: props[all,asynchronous,dry_run,exact_topics,pattern,topic,topics] req[]
rein_concept_history: props[limit,memoir,name] req[memoir,name]
rein_concept_state: props[cluster_id,concept_id,query_type] req[concept_id]
rein_concept_summary_refresh: props[concept_id,dry_run] req[]
rein_consolidate: props[all,dry_run,merge_variants,pattern,summary,topic,topics] req[]
rein_dedup: props[dry_run,merge_variants] req[]
rein_dedup_concepts: props[] req[]
rein_evidence: props[canonical_id,limit] req[canonical_id]
rein_feedback: props[helpful,interaction,kind,memory_ids,metadata,query,recall_id,request_id,synthesis_id] req[]
rein_feedback_concept_summary: props[concept_id,concept_summary_id,interaction,living_summary_id,metadata,recall_id] req[concept_id,interaction,recall_id]
rein_forget: props[id] req[id]
rein_gc: props[dry_run,threshold] req[]
rein_health: props[topic] req[]
rein_ingest_session: props[agent_label,async_mode,compact_summary,content,is_subagent,session_id,started_at,summary,title,tool_outputs,turns] req[]
rein_judge_concept_summary: props[concept_summary_id,judge_model_override] req[concept_summary_id]
rein_judge_synthesis: props[judge_model_override,synthesis_id] req[synthesis_id]
rein_list_topics: props[] req[]
rein_memoir_add_concept: props[definition,labels,memoir,name] req[definition,memoir,name]
rein_memoir_create: props[description,name] req[name]
rein_memoir_export: props[format,name] req[name]
rein_memoir_inspect: props[depth,memoir,name] req[memoir,name]
rein_memoir_link: props[from,memoir,relation,to] req[from,memoir,relation,to]
rein_memoir_list: props[] req[]
rein_memoir_refine: props[definition,memoir,name] req[definition,memoir,name]
rein_memoir_search: props[limit,memoir,query] req[memoir,query]
rein_memoir_search_all: props[limit,query] req[query]
rein_memoir_show: props[name] req[name]
rein_organize: props[max_links] req[]
rein_recall: props[expand,from,keyword,limit,query,synthesize,to,topic] req[query]
rein_recent: props[limit] req[]
rein_resummerize: props[canonical_id,dry_run] req[]
rein_stats: props[] req[]
rein_store: props[content,importance,keywords,topic] req[content,topic]
rein_timeline: props[from,limit,to] req[]
rein_trust_measurement: props[] req[]
rein_update: props[content,id,importance] req[content,id]";
        assert_eq!(
            snapshot.trim(),
            GOLDEN.trim(),
            "MCP tool arg surface changed. If intentional, update GOLDEN + docs.\nACTUAL:\n{snapshot}"
        );
        assert_eq!(
            lines.len(),
            40,
            "expected 40 MCP tools; got {}",
            lines.len()
        );
    }

    #[test]
    fn v1_path_is_normalized_to_api_alias() {
        // /v1/<resource> rewrites to /api/<resource>, query preserved.
        let mut req = hyper::Request::builder()
            .uri("/v1/memories?limit=5")
            .body(())
            .unwrap();
        normalize_versioned_api_path(&mut req);
        assert_eq!(req.uri().path(), "/api/memories");
        assert_eq!(req.uri().query(), Some("limit=5"));

        // /api/* is untouched.
        let mut req = hyper::Request::builder()
            .uri("/api/store")
            .body(())
            .unwrap();
        normalize_versioned_api_path(&mut req);
        assert_eq!(req.uri().path(), "/api/store");

        // A bare /v1 (no resource) is left alone — falls through like /api.
        let mut req = hyper::Request::builder().uri("/v1").body(()).unwrap();
        normalize_versioned_api_path(&mut req);
        assert_eq!(req.uri().path(), "/v1");

        // Non-API paths untouched.
        let mut req = hyper::Request::builder().uri("/mcp").body(()).unwrap();
        normalize_versioned_api_path(&mut req);
        assert_eq!(req.uri().path(), "/mcp");
    }

    /// `run_http` refuses to start on a hub database under
    /// `loopback_only` or `public`, before it binds or starts anything.
    #[tokio::test]
    async fn the_http_server_does_not_start_on_a_hub_under_loopback_only_or_public() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut config = ReinConfig::default();
        config.database.path = dir.path().join("hub.db").to_string_lossy().into_owned();
        config.hooks.buffer_dir = dir.path().join("buffer").to_string_lossy().into_owned();
        config.embedding.provider = "none".to_string();
        config.server.background_warmup = false;
        config.server.sse_bind = "127.0.0.1".to_string();
        config.server.sse_port = 0;
        {
            let store = config.open_store().unwrap();
            crate::hub::server::enable(&store, &config).unwrap();
        }
        for auth in [
            crate::config::AuthPolicyConfig::LoopbackOnly,
            crate::config::AuthPolicyConfig::Public,
        ] {
            config.server.auth = Some(auth);
            let refused =
                tokio::time::timeout(std::time::Duration::from_secs(20), run_http(config.clone()))
                    .await
                    .expect("it refuses instead of serving")
                    .expect_err("a hub is not served under this policy");
            assert_eq!(refused.to_string(), crate::hub::server::HUB_NEEDS_AUTH);
        }
    }

    // ── what a start does for a hub's recorded work ──────────────────

    /// A hub database in `dir` with a scrub recorded as still to do, as a
    /// process that was killed after a forget leaves it.
    fn hub_with_recorded_work(dir: &tempfile::TempDir, warmup: bool) -> ReinConfig {
        let mut config = ReinConfig::default();
        config.database.path = dir.path().join("hub.db").to_string_lossy().into_owned();
        config.hooks.buffer_dir = dir.path().join("buffer").to_string_lossy().into_owned();
        config.embedding.provider = "none".to_string();
        config.embedding.dimensions = 8;
        config.server.background_warmup = warmup;
        let store = config.open_store().unwrap();
        crate::hub::server::enable(&store, &config).unwrap();
        record_a_scrub(&config);
        config
    }

    fn record_a_scrub(config: &ReinConfig) {
        let store = config.open_store().unwrap();
        crate::hub::state::set(
            store.conn(),
            crate::hub::server::ingest::KEY_SCRUB_PENDING,
            "a-token-of-a-removal",
        )
        .unwrap();
    }

    fn recorded_work(config: &ReinConfig) -> crate::hub::server::ingest::Settled {
        let store = config.open_store().unwrap();
        crate::hub::server::ingest::pending(store.conn())
    }

    /// Waits until nothing is recorded any more; fails after ten seconds.
    fn wait_until_settled(config: &ReinConfig, when: &str) {
        let give_up = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !recorded_work(config).is_done() {
            assert!(
                std::time::Instant::now() < give_up,
                "the recorded work was not done {when}"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    /// A start without the background warmup settles what is recorded.
    #[test]
    fn a_start_without_warmup_settles_recorded_hub_work() {
        let dir = tempfile::TempDir::new().unwrap();
        let config = hub_with_recorded_work(&dir, false);
        assert!(recorded_work(&config).scrub_pending);
        start_background_work(&config);
        wait_until_settled(&config, "by a start without warmup");
    }

    /// A start with the background warmup settles what is recorded before
    /// the warmup begins, which can take minutes, and again when it is
    /// over.
    #[test]
    fn a_start_with_warmup_settles_recorded_hub_work_before_and_after_it() {
        let dir = tempfile::TempDir::new().unwrap();
        let config = hub_with_recorded_work(&dir, true);
        let (reached, was_reached) = std::sync::mpsc::channel::<()>();
        let (go_on, may_go_on) = std::sync::mpsc::channel::<()>();
        BEFORE_WARMUP.lock().unwrap().insert(
            config.resolve_db_path(),
            Box::new(move || {
                let _ = reached.send(());
                let _ = may_go_on.recv_timeout(std::time::Duration::from_secs(30));
            }),
        );
        start_background_work(&config);
        was_reached
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the warmup thread got as far as the warmup");
        assert!(
            recorded_work(&config).is_done(),
            "settled before the warmup began"
        );
        // What could not be done while the warmup ran.
        record_a_scrub(&config);
        go_on.send(()).unwrap();
        wait_until_settled(&config, "after the warmup");
    }

    /// A warmup that ends by a panic is followed by the settle all the
    /// same.
    #[test]
    fn a_warmup_that_panics_is_still_followed_by_the_settle() {
        let dir = tempfile::TempDir::new().unwrap();
        let config = hub_with_recorded_work(&dir, true);
        let later = config.clone();
        let (wrote, has_written) = std::sync::mpsc::channel::<()>();
        BEFORE_WARMUP.lock().unwrap().insert(
            config.resolve_db_path(),
            Box::new(move || {
                // What could not be done while the warmup ran.
                record_a_scrub(&later);
                let _ = wrote.send(());
                panic!("a warmup that fails unexpectedly, for the test");
            }),
        );
        start_background_work(&config);
        has_written
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the warmup thread got as far as the warmup");
        wait_until_settled(&config, "after a warmup that panicked");
    }

    /// A running server finds work that something else recorded (a
    /// removal command of another process) without a push or a restart,
    /// and its look ends when the server is told to stop.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_running_server_finds_recorded_hub_work_and_stops_looking_at_shutdown() {
        let dir = tempfile::TempDir::new().unwrap();
        let config = hub_with_recorded_work(&dir, false);
        let cancel = CancellationToken::new();
        let looking = tokio::spawn(look_for_hub_work(
            config.clone(),
            std::time::Duration::from_millis(20),
            cancel.clone(),
        ));
        let waiting = config.clone();
        tokio::task::spawn_blocking(move || wait_until_settled(&waiting, "by the server's look"))
            .await
            .unwrap();
        // Recorded again later: found again.
        record_a_scrub(&config);
        let waiting = config.clone();
        tokio::task::spawn_blocking(move || wait_until_settled(&waiting, "by a later look"))
            .await
            .unwrap();
        cancel.cancel();
        tokio::time::timeout(std::time::Duration::from_secs(5), looking)
            .await
            .expect("the look ends when the server stops")
            .unwrap();
    }

    // ── a client that connects and does not send ─────────────────────

    /// A server on a loopback port that answers every request with `ok`,
    /// served through [`serve_http_connection`] with short timeouts.
    async fn slow_client_server() -> std::net::SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let service = hyper::service::service_fn(
                        |_req: hyper::Request<hyper::body::Incoming>| async {
                            Ok::<_, std::convert::Infallible>(hyper::Response::new(
                                http_body_util::Full::new(bytes::Bytes::from_static(b"ok")),
                            ))
                        },
                    );
                    let _ = serve_http_connection(
                        stream,
                        service,
                        HttpTimeouts {
                            first_request: std::time::Duration::from_millis(300),
                            header_read: std::time::Duration::from_millis(300),
                        },
                    )
                    .await;
                });
            }
        });
        address
    }

    /// Sends `first`, then reads until the server closes the connection or
    /// five seconds pass. Returns what was read and whether it was closed.
    async fn send_and_wait(address: std::net::SocketAddr, first: &[u8]) -> (String, bool) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
        stream.write_all(first).await.unwrap();
        let mut read = Vec::new();
        let closed = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            stream.read_to_end(&mut read),
        )
        .await
        .is_ok();
        (String::from_utf8_lossy(&read).into_owned(), closed)
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_client_that_does_not_finish_its_request_head_is_dropped() {
        let address = slow_client_server().await;
        for (what, first) in [
            ("nothing", &b""[..]),
            ("half a request line", &b"GET / HT"[..]),
            (
                "headers without their end",
                &b"GET / HTTP/1.1\r\nHost: x\r\n"[..],
            ),
            ("half an HTTP/2 preface", &b"PRI * HTTP/2.0\r\n"[..]),
        ] {
            let (read, closed) = send_and_wait(address, first).await;
            assert!(closed, "{what}: the connection stayed open");
            assert!(!read.contains("200 OK"), "{what}: {read}");
        }
        // A request that does arrive is answered, and the connection it
        // came on is closed once no further request follows in time.
        let (read, closed) = send_and_wait(address, b"GET / HTTP/1.1\r\nHost: x\r\n\r\n").await;
        assert!(read.starts_with("HTTP/1.1 200 OK"), "{read}");
        assert!(read.ends_with("ok"), "{read}");
        assert!(
            closed,
            "an idle connection is closed after the header timeout"
        );
    }

    /// A request that takes longer than the first-request deadline to
    /// answer is not cut off: the deadline is for the head to arrive.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_request_that_arrived_is_not_cut_off_by_the_first_request_deadline() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let service =
                hyper::service::service_fn(|_req: hyper::Request<hyper::body::Incoming>| async {
                    tokio::time::sleep(std::time::Duration::from_millis(900)).await;
                    Ok::<_, std::convert::Infallible>(hyper::Response::new(
                        http_body_util::Full::new(bytes::Bytes::from_static(b"late")),
                    ))
                });
            let _ = serve_http_connection(
                stream,
                service,
                HttpTimeouts {
                    first_request: std::time::Duration::from_millis(300),
                    header_read: std::time::Duration::from_millis(300),
                },
            )
            .await;
        });
        let (read, _) = send_and_wait(
            address,
            b"GET / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(read.starts_with("HTTP/1.1 200 OK"), "{read}");
        assert!(read.ends_with("late"), "{read}");
    }

    /// A response that is still being sent when the time for a request
    /// head has passed is not cut off, on a connection that is kept alive:
    /// that time runs only while the server waits for a head. The
    /// connection is closed once it has been idle that long afterwards.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_response_that_streams_past_the_header_timeout_is_not_cut_off() {
        const PARTS: u8 = 4;
        let header_read = std::time::Duration::from_millis(300);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let service =
                hyper::service::service_fn(|_req: hyper::Request<hyper::body::Incoming>| async {
                    // A part every 250 ms: one second in all.
                    let parts = futures_util::stream::unfold(0u8, |sent| async move {
                        if sent == PARTS {
                            return None;
                        }
                        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
                        let part = bytes::Bytes::from(format!("part {sent};"));
                        Some((
                            Ok::<_, std::convert::Infallible>(hyper::body::Frame::data(part)),
                            sent + 1,
                        ))
                    });
                    Ok::<_, std::convert::Infallible>(hyper::Response::new(
                        http_body_util::StreamBody::new(parts),
                    ))
                });
            let _ = serve_http_connection(
                stream,
                service,
                HttpTimeouts {
                    first_request: header_read,
                    header_read,
                },
            )
            .await;
        });
        let began = std::time::Instant::now();
        let (read, closed) = send_and_wait(address, b"GET / HTTP/1.1\r\nHost: x\r\n\r\n").await;
        assert!(read.starts_with("HTTP/1.1 200 OK"), "{read}");
        assert!(
            read.to_ascii_lowercase()
                .contains("transfer-encoding: chunked"),
            "{read}"
        );
        for part in 0..PARTS {
            assert!(read.contains(&format!("part {part};")), "{read}");
        }
        assert!(read.ends_with("0\r\n\r\n"), "the last chunk: {read}");
        assert!(began.elapsed() > header_read * 3, "{:?}", began.elapsed());
        assert!(closed, "an idle connection is closed afterwards");
    }

    // ── how many connections are served, and a listener that fails ───────

    /// A connection is served only while a permit is free: with two
    /// permits the third connection waits in the listener's queue until
    /// one of the first two has ended.
    #[tokio::test(flavor = "multi_thread")]
    async fn no_more_connections_are_served_at_a_time_than_there_are_permits() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::AsyncReadExt;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let served = Arc::new(AtomicUsize::new(0));
        let counting = served.clone();
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let accepting = tokio::spawn(async move {
            accept_loop(
                &listener,
                Arc::new(tokio::sync::Semaphore::new(2)),
                &WindowCount::new(),
                async {
                    let _ = stopped.await;
                },
                move |mut stream: tokio::net::TcpStream, _| {
                    counting.fetch_add(1, Ordering::SeqCst);
                    // Served until the client closes.
                    async move {
                        let mut byte = [0u8; 1];
                        let _ = stream.read(&mut byte).await;
                    }
                },
            )
            .await;
        });
        let wait_for = |count: usize| {
            let served = served.clone();
            async move {
                tokio::time::timeout(std::time::Duration::from_secs(10), async {
                    while served.load(Ordering::SeqCst) < count {
                        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                    }
                })
                .await
                .unwrap_or_else(|_| panic!("{count} connections were never served"));
            }
        };
        let first = tokio::net::TcpStream::connect(address).await.unwrap();
        let _second = tokio::net::TcpStream::connect(address).await.unwrap();
        let _third = tokio::net::TcpStream::connect(address).await.unwrap();
        wait_for(2).await;
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        assert_eq!(served.load(Ordering::SeqCst), 2, "the third waits");
        drop(first);
        wait_for(3).await;
        stop.send(()).unwrap();
        accepting.await.unwrap();
    }

    /// A listener that fails `fail` times and then has nothing more.
    struct FailingListener {
        fail: usize,
        asked: std::sync::Mutex<Vec<tokio::time::Instant>>,
    }

    impl Accepts for FailingListener {
        type Conn = tokio::io::DuplexStream;
        async fn accept(&self) -> std::io::Result<(Self::Conn, std::net::SocketAddr)> {
            let asked = {
                let mut asked = self.asked.lock().unwrap();
                asked.push(tokio::time::Instant::now());
                asked.len()
            };
            if asked <= self.fail {
                tokio::task::yield_now().await;
                // "Too many open files".
                return Err(std::io::Error::from_raw_os_error(24));
            }
            std::future::pending().await
        }
    }

    /// A listener that answers each accept with the next step of a script
    /// and has nothing more after the last.
    struct ScriptedListener {
        /// `true`: a connection. `false`: "too many open files".
        script: Vec<bool>,
        asked: std::sync::Mutex<Vec<tokio::time::Instant>>,
    }

    impl Accepts for ScriptedListener {
        type Conn = tokio::io::DuplexStream;
        async fn accept(&self) -> std::io::Result<(Self::Conn, std::net::SocketAddr)> {
            let asked = {
                let mut asked = self.asked.lock().unwrap();
                asked.push(tokio::time::Instant::now());
                asked.len()
            };
            match self.script.get(asked - 1) {
                Some(true) => Ok((
                    tokio::io::duplex(8).0,
                    std::net::SocketAddr::from(([127, 0, 0, 1], 1)),
                )),
                Some(false) => {
                    tokio::task::yield_now().await;
                    Err(std::io::Error::from_raw_os_error(24))
                }
                None => std::future::pending().await,
            }
        }
    }

    /// After a connection could not be accepted the loop waits before it
    /// asks again, each time twice as long and never longer than a second;
    /// a connection that is accepted makes the next wait the first one
    /// again; and it still ends at once when the server is told to stop.
    /// The waits are the times between two accepts as the listener saw
    /// them.
    #[tokio::test]
    async fn the_accept_loop_waits_longer_after_each_error_and_still_stops() {
        // The waits the constants give until the longest has come twice.
        let mut doubling = vec![ACCEPT_RETRY_FIRST];
        while doubling
            .iter()
            .filter(|wait| **wait == ACCEPT_RETRY_MOST)
            .count()
            < 2
        {
            let last = *doubling.last().unwrap();
            doubling.push((last * 2).min(ACCEPT_RETRY_MOST));
        }
        // That many errors, a connection, one more error.
        let mut script = vec![false; doubling.len()];
        script.extend([true, false]);
        let asks = script.len() + 1;
        let listener = Arc::new(ScriptedListener {
            script,
            asked: std::sync::Mutex::new(Vec::new()),
        });
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let accepting = tokio::spawn({
            let listener = listener.clone();
            async move {
                accept_loop(
                    &*listener,
                    Arc::new(tokio::sync::Semaphore::new(4)),
                    &WindowCount::new(),
                    async {
                        let _ = stopped.await;
                    },
                    |_conn: tokio::io::DuplexStream, _| async {},
                )
                .await;
            }
        });
        while listener.asked.lock().unwrap().len() < asks {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        let asked = listener.asked.lock().unwrap().clone();
        let waits: Vec<std::time::Duration> =
            asked.windows(2).map(|pair| pair[1] - pair[0]).collect();
        let (after_errors, rest) = waits.split_at(doubling.len());
        for (n, (wait, least)) in after_errors.iter().zip(&doubling).enumerate() {
            assert!(
                wait >= least,
                "wait {n} was {wait:?}, not {least:?}: {waits:?}"
            );
        }
        // The longest wait is not doubled: the second one of that length
        // would have been four times as long.
        let at_the_ceiling = after_errors[after_errors.len() - 1];
        assert!(
            at_the_ceiling < ACCEPT_RETRY_MOST * 2,
            "a wait of {at_the_ceiling:?} after the longest was reached: {waits:?}"
        );
        // After the connection: asked again at once, and the error after
        // it is waited for as a first one.
        let [after_the_connection, after_the_next_error] = rest else {
            panic!("{waits:?}");
        };
        assert!(*after_the_connection < ACCEPT_RETRY_MOST / 2, "{waits:?}");
        assert!(
            (ACCEPT_RETRY_FIRST..ACCEPT_RETRY_MOST / 2).contains(after_the_next_error),
            "the wait after a connection was {after_the_next_error:?}: {waits:?}"
        );
        stop.send(()).unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(5), accepting)
            .await
            .expect("the loop ends when told to stop")
            .unwrap();
    }

    /// With no permit free the loop accepts nothing, and still ends when
    /// the server is told to stop.
    #[tokio::test]
    async fn the_accept_loop_stops_while_it_waits_for_a_permit() {
        let listener = Arc::new(FailingListener {
            fail: 0,
            asked: std::sync::Mutex::new(Vec::new()),
        });
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let accepting = tokio::spawn({
            let listener = listener.clone();
            async move {
                accept_loop(
                    &*listener,
                    Arc::new(tokio::sync::Semaphore::new(0)),
                    &WindowCount::new(),
                    async {
                        let _ = stopped.await;
                    },
                    |_conn: tokio::io::DuplexStream, _| async {},
                )
                .await;
            }
        });
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        assert!(
            listener.asked.lock().unwrap().is_empty(),
            "nothing is accepted without a permit"
        );
        stop.send(()).unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(5), accepting)
            .await
            .expect("the loop ends when told to stop")
            .unwrap();
    }

    /// An HTTP/2 client that has sent a request and then stops answering
    /// (it acknowledges no ping) is dropped.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_http2_client_that_stops_answering_is_dropped() {
        let address = slow_client_server().await;
        let mut first = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n".to_vec();
        // An empty SETTINGS frame.
        first.extend_from_slice(&[0, 0, 0, 4, 0, 0, 0, 0, 0]);
        // HEADERS on stream 1, end of headers and of the stream:
        // `:method GET`, `:scheme http`, `:path /` from the static table.
        first.extend_from_slice(&[0, 0, 3, 1, 5, 0, 0, 0, 1, 0x82, 0x86, 0x84]);
        let (read, closed) = send_and_wait(address, &first).await;
        assert!(read.contains("ok"), "the request was answered: {read:?}");
        assert!(closed, "the connection stayed open");
    }

    /// An HTTP/2 request arrives with its host in the URI authority and no
    /// `Host` header; the host guard accepts it when that authority is an
    /// allowed host.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_http2_request_without_a_host_header_passes_the_host_guard() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let Ok((stream, _)) = listener.accept().await else {
                return;
            };
            let service = hyper::service::service_fn(
                move |req: hyper::Request<hyper::body::Incoming>| async move {
                    let verdict = if req.headers().contains_key(hyper::header::HOST) {
                        "host-header"
                    } else {
                        match validate_http_request_host(
                            req.headers(),
                            req.uri(),
                            "127.0.0.1",
                            None,
                        ) {
                            Ok(_) => "allowed",
                            Err(_) => "rejected",
                        }
                    };
                    Ok::<_, std::convert::Infallible>(hyper::Response::new(
                        http_body_util::Full::new(bytes::Bytes::from_static(verdict.as_bytes())),
                    ))
                },
            );
            let _ = serve_http_connection(
                stream,
                service,
                HttpTimeouts {
                    first_request: std::time::Duration::from_secs(5),
                    header_read: std::time::Duration::from_secs(5),
                },
            )
            .await;
        });
        let client = reqwest::Client::builder()
            .http2_prior_knowledge()
            .no_proxy()
            .build()
            .unwrap();
        let answer = client
            .get(format!("http://{address}/api/health"))
            .send()
            .await
            .expect("the response arrives");
        assert_eq!(answer.version(), reqwest::Version::HTTP_2);
        assert_eq!(answer.text().await.unwrap(), "allowed");
    }

    /// An HTTP/2 client that is there keeps its connection through a
    /// ping: a response that takes longer than the ping interval and the
    /// wait for the ping's answer together arrives, because the client
    /// answered the ping meanwhile. A client that sends the same request
    /// to the same server and answers no ping never sees that response:
    /// its connection is closed first, which is what makes the first half
    /// say something.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_http2_client_that_answers_keeps_a_slow_response() {
        // A ping goes out after this long without a frame from the client.
        const PING_AFTER: std::time::Duration = std::time::Duration::from_millis(200);
        // How long its answer may take. Seconds, so that a busy machine
        // has time to answer one.
        const PING_ANSWER: std::time::Duration = std::time::Duration::from_secs(4);
        // The response comes after the connection of a client that
        // answered no ping has been closed.
        let late = PING_AFTER + PING_ANSWER + std::time::Duration::from_secs(1);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let service = hyper::service::service_fn(
                        move |_req: hyper::Request<hyper::body::Incoming>| async move {
                            tokio::time::sleep(late).await;
                            Ok::<_, std::convert::Infallible>(hyper::Response::new(
                                http_body_util::Full::new(bytes::Bytes::from_static(b"late")),
                            ))
                        },
                    );
                    let _ = serve_http_connection(
                        stream,
                        service,
                        HttpTimeouts {
                            first_request: PING_ANSWER,
                            header_read: PING_AFTER,
                        },
                    )
                    .await;
                });
            }
        });
        let answering = async {
            let client = reqwest::Client::builder()
                .http2_prior_knowledge()
                .no_proxy()
                .build()
                .unwrap();
            let answer = client
                .get(format!("http://{address}/"))
                .send()
                .await
                .expect("the response arrives");
            assert_eq!(answer.version(), reqwest::Version::HTTP_2);
            assert_eq!(answer.text().await.unwrap(), "late");
        };
        let silent = async {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let mut first = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n".to_vec();
            // An empty SETTINGS frame, then HEADERS on stream 1 (end of
            // headers and of the stream): `:method GET`, `:scheme http`,
            // `:path /` from the static table.
            first.extend_from_slice(&[0, 0, 0, 4, 0, 0, 0, 0, 0]);
            first.extend_from_slice(&[0, 0, 3, 1, 5, 0, 0, 0, 1, 0x82, 0x86, 0x84]);
            let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
            stream.write_all(&first).await.unwrap();
            let mut read = Vec::new();
            let closed = tokio::time::timeout(late * 3, stream.read_to_end(&mut read))
                .await
                .is_ok();
            assert!(
                closed,
                "the connection of a client that answers no ping stayed open"
            );
            assert!(
                !String::from_utf8_lossy(&read).contains("late"),
                "a client that answered no ping got the response: the response is not \
                 slower than a ping and the wait for its answer"
            );
        };
        tokio::join!(answering, silent);
    }

    #[test]
    fn the_connection_cap_is_what_the_descriptor_limit_leaves() {
        // 256 descriptors, 20 open, 20 other database connections, 74
        // index files: 100 are left, four per connection.
        assert_eq!(connection_cap(256, 20, 20, 74), Some(25));
        // A limit that leaves less than one connection's worth.
        assert_eq!(connection_cap(159, 20, 20, 74), None);
        assert_eq!(connection_cap(160, 20, 20, 74), Some(1));
        assert_eq!(connection_cap(100, 20, 20, 74), None);
        assert_eq!(connection_cap(0, 0, 0, 0), None);
        // A huge limit is as many permits as a semaphore can hold.
        assert_eq!(
            connection_cap(u64::MAX, 0, 0, 0),
            Some(tokio::sync::Semaphore::MAX_PERMITS)
        );
        // What this build reserves leaves a usable number when the limit
        // stays at the lowest a service usually starts with (256, what
        // launchd gives one), with as much open at start as a server has
        // (a few dozen).
        let other = crate::store::pool::default_pool_size()
            + crate::store::pool::default_feedback_queue_pool_size()
            + crate::mcp::device_push::MAX_DEVICE_LOOKUPS;
        let index_files = crate::store::tantivy_fts::descriptors_while_writing();
        let at_256 = connection_cap(256, 40, other as u64, index_files as u64);
        assert!(
            at_256.is_some_and(|cap| cap >= 16),
            "{at_256:?} connections at a limit of 256 ({other} other connections, \
             {index_files} index files)"
        );
        // This process: a limit that can be read gives a cap within it.
        // The limit is read after the cap: another test may raise it, and
        // none lowers it.
        if descriptor_limit().is_some() {
            let cap = connection_cap_for();
            let limit = descriptor_limit().expect("a limit that was there stays");
            assert!(cap >= 1 && cap as u64 <= limit.max(1), "{cap} of {limit}");
            assert!(open_descriptors().is_some_and(|open| open >= 3));
        }
    }

    #[test]
    fn the_descriptor_limit_is_raised_to_the_hard_limit_or_what_the_kernel_allows() {
        // (soft, hard, per process) -> what is asked for.
        let rows = [
            // A service under launchd: 256, no hard limit, the kernel's
            // number bounds it.
            (Some(256), None, Some(61_440), Some(61_440)),
            // The usual Linux service: up to the hard limit.
            (Some(1024), Some(524_288), None, Some(524_288)),
            // Both bound it: the lower one.
            (Some(256), Some(1_000_000), Some(61_440), Some(61_440)),
            (Some(256), Some(1024), Some(61_440), Some(1024)),
            // Never lowered: a soft limit above what would be asked for
            // stays, and so does one that is at the hard limit.
            (Some(1_048_576), None, Some(61_440), None),
            (Some(4096), Some(4096), None, None),
            (Some(61_440), None, Some(61_440), None),
            // Nothing bounds it: nothing to ask for.
            (Some(256), None, None, None),
            // No soft limit: nothing to raise.
            (None, None, Some(61_440), None),
            (None, Some(4096), None, None),
        ];
        for (soft, hard, per_process, asked) in rows {
            assert_eq!(
                descriptor_limit_to_ask_for(soft, hard, per_process),
                asked,
                "soft {soft:?}, hard {hard:?}, per process {per_process:?}"
            );
        }
    }

    #[test]
    fn a_process_can_open_no_more_than_the_kernel_lets_one_process_have() {
        assert_eq!(descriptors_usable(Some(256), Some(61_440)), Some(256));
        assert_eq!(
            descriptors_usable(Some(1_048_576), Some(61_440)),
            Some(61_440)
        );
        assert_eq!(descriptors_usable(None, Some(61_440)), Some(61_440));
        assert_eq!(descriptors_usable(Some(1024), None), Some(1024));
        assert_eq!(descriptors_usable(None, None), None);
    }

    /// A server that is started with a soft limit of 256 descriptors (what
    /// launchd gives a service) raises it and serves more connections than
    /// 256 descriptors leave. The limit is lowered in a child process, a
    /// second run of this test, so that the limit of the process the tests
    /// run in is not touched.
    #[cfg(unix)]
    #[test]
    fn a_server_started_with_256_descriptors_raises_its_limit() {
        use std::os::unix::process::CommandExt;
        const CHILD: &str = "REIN_TEST_DESCRIPTOR_LIMIT_CHILD";
        const NAME: &str =
            "mcp::server::tests::a_server_started_with_256_descriptors_raises_its_limit";
        if std::env::var_os(CHILD).is_some() {
            let before = descriptor_limit();
            let cap_before = connection_cap_for();
            raise_descriptor_limit();
            let after = descriptor_limit();
            let cap_after = connection_cap_for();
            println!(
                "limits: {} {} {cap_before} {cap_after}",
                before.unwrap_or(0),
                after.unwrap_or(0)
            );
            return;
        }
        let hard = descriptor_rlimit().expect("the limit is read").rlim_max;
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child
            .args(["--exact", NAME, "--nocapture", "--test-threads=1"])
            .env(CHILD, "1");
        // SAFETY: between fork and exec only `setrlimit` is called, which
        // is async-signal-safe, with a value on the stack.
        unsafe {
            child.pre_exec(move || {
                let low = libc::rlimit {
                    rlim_cur: 256,
                    rlim_max: hard,
                };
                if libc::setrlimit(libc::RLIMIT_NOFILE, &low) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let output = child.output().expect("the test runs again as a child");
        let text = String::from_utf8_lossy(&output.stdout).into_owned();
        assert!(output.status.success(), "{text}");
        let numbers: Vec<u64> = text
            .lines()
            .find_map(|line| line.split("limits: ").nth(1))
            .unwrap_or_else(|| panic!("the child printed no limits: {text}"))
            .split_whitespace()
            .map(|number| number.parse().unwrap())
            .collect();
        let [before, after, cap_before, cap_after] = numbers[..] else {
            panic!("four numbers: {text}");
        };
        eprintln!("descriptor limit {before} -> {after}, connections {cap_before} -> {cap_after}");
        assert_eq!(before, 256, "the child started at 256");
        let asked = descriptor_limit_to_ask_for(Some(256), finite(hard), descriptors_per_process());
        // Where the kernel has a number for one process there is always
        // something to ask for from 256.
        #[cfg(target_vendor = "apple")]
        assert!(asked.is_some());
        match asked {
            Some(asked) => {
                assert_eq!(after, asked, "raised to what was asked for");
                assert!(cap_before < 64, "{cap_before} connections at 256");
                assert!(cap_after > cap_before, "{cap_before} -> {cap_after}");
            }
            // A hard limit of 256 leaves nothing to raise.
            None => assert_eq!((after, cap_after), (256, cap_before)),
        }
    }

    /// Runs `body` and returns what it logged at every level, on this
    /// thread.
    fn logged<T>(body: impl FnOnce() -> T) -> (T, String) {
        let captured = crate::hub::tests::Captured::default();
        let capture = tracing::Dispatch::new(
            tracing_subscriber::fmt()
                .with_max_level(tracing::Level::TRACE)
                .with_ansi(false)
                .with_writer(captured.clone())
                .finish(),
        );
        // A second dispatcher keeps `tracing` from taking the fast path of
        // a single one, which would bypass the thread's default.
        let _second = tracing::Dispatch::new(tracing_subscriber::registry());
        let value = tracing::dispatcher::with_default(&capture, body);
        let log = String::from_utf8(captured.0.lock().unwrap().clone()).unwrap();
        (value, log)
    }

    /// A listener with a client always waiting; each connection says a
    /// documentation address is its peer.
    struct BusyListener;

    impl Accepts for BusyListener {
        type Conn = tokio::io::DuplexStream;
        async fn accept(&self) -> std::io::Result<(Self::Conn, std::net::SocketAddr)> {
            let (ours, _theirs) = tokio::io::duplex(8);
            Ok((ours, "203.0.113.7:4321".parse().unwrap()))
        }
    }

    /// When every connection the server serves at a time is in use, one
    /// WARN line says so, with how often and no address; how often it
    /// happened after that is counted for the next line, a window later.
    #[test]
    fn a_server_with_every_connection_in_use_says_so_once_per_window() {
        let all_in_use = WindowCount::new();
        let ((), log) = logged(|| {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .build()
                .unwrap();
            runtime.block_on(async {
                let serving = Arc::new(tokio::sync::Semaphore::new(0));
                let served = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
                let accepting = accept_loop(
                    &BusyListener,
                    Arc::new(tokio::sync::Semaphore::new(2)),
                    &all_in_use,
                    async {
                        let _ = stopped.await;
                    },
                    |_conn: tokio::io::DuplexStream, _| {
                        let serving = serving.clone();
                        let served = served.clone();
                        async move {
                            served.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                            // Served until the test lets one end.
                            serving.acquire().await.unwrap().forget();
                        }
                    },
                );
                let driving = async {
                    let wait_for = |count: usize| {
                        let served = served.clone();
                        async move {
                            while served.load(std::sync::atomic::Ordering::SeqCst) < count {
                                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                            }
                            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                        }
                    };
                    // Two are served and the third waits: in use once.
                    wait_for(2).await;
                    // One ends, the third is served: in use a second time.
                    serving.add_permits(1);
                    wait_for(3).await;
                    serving.add_permits(1);
                    wait_for(4).await;
                    stop.send(()).unwrap();
                };
                tokio::time::timeout(std::time::Duration::from_secs(10), async {
                    tokio::join!(accepting, driving)
                })
                .await
                .expect("the loop ends when told to stop");
            });
        });
        let warnings: Vec<&str> = log.lines().filter(|line| line.contains("WARN")).collect();
        assert_eq!(warnings.len(), 1, "{log}");
        assert!(warnings[0].contains("times=1"), "{log}");
        assert!(warnings[0].contains("connections=2"), "{log}");
        assert!(!log.contains("203.0.113.7"), "{log}");
        // Three times in all; the two without a line are in the next one.
        let later = std::time::Instant::now() + crate::mcp::device_push::FAILURE_WINDOW;
        assert_eq!(all_in_use.record(later), Some(3));
    }

    #[test]
    fn a_window_count_reports_the_first_and_then_once_per_window() {
        let count = WindowCount::new();
        let start = std::time::Instant::now();
        assert_eq!(count.record(start), Some(1));
        for _ in 0..40 {
            assert_eq!(
                count.record(start + std::time::Duration::from_secs(1)),
                None
            );
        }
        let later = start + crate::mcp::device_push::FAILURE_WINDOW;
        assert_eq!(count.record(later), Some(41), "none is lost");
        assert_eq!(count.record(later), None);
    }
}
