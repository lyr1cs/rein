//! HTTP client for the hub's push endpoint.
//!
//! One request: `POST {hub_url}/api/sync/push` with the device's bearer
//! token. The hub URL is checked against the URL policy before a client
//! exists, so nothing is ever sent to an address the policy refuses.
//!
//! Errors are bare variants on purpose: the text of a transport or parse
//! error can quote the URL or what the hub sent, and neither belongs in a
//! log line or an error message.

use crate::hub::protocol::{PushRequest, PushResponse, HUB_PROTOCOL_VERSION};
use reqwest::header::{HeaderValue, AUTHORIZATION, CONTENT_TYPE};
use std::net::IpAddr;
use std::time::Duration;

/// Path of the push endpoint below the hub URL.
pub const PUSH_PATH: &str = "/api/sync/push";

/// The largest response body the client reads. A larger one is not an
/// answer of this protocol.
pub const MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

/// Why a push request did not produce an answer to act on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PushError {
    /// The hub URL cannot be used; no request was made.
    Config,
    /// The hub refused the token (HTTP 401), or there is none, or it
    /// cannot be sent as a header value.
    Unauthorized,
    /// The hub's side refused the request with HTTP 403. A hub answers a
    /// token it does not know with 401, so this is not about the token:
    /// the host name of the URL is not one the hub accepts
    /// (`[server].allowed_hosts`), or something in front of the hub
    /// refused the request.
    Forbidden,
    /// No usable answer: transport failure, a connection that could not
    /// be made in time, HTTP 408, 429 or 5xx.
    Unreachable,
    /// The connection was made and the request got no answer within the
    /// time one request is given ([`Transport::timeout`]), which runs
    /// from the start of the request to the end of the answer and so
    /// includes sending the body.
    Timeout,
    /// A 2xx answer whose body is not a push response of this protocol, or
    /// is larger than [`MAX_RESPONSE_BYTES`].
    Protocol,
    /// Any other non-2xx status.
    Status(u16),
}

/// How the client connects. [`Transport::default`] is what a real push
/// uses; tests shorten the timeouts and switch the proxies off.
#[derive(Debug, Clone, Copy)]
pub struct Transport {
    pub connect_timeout: Duration,
    pub timeout: Duration,
    /// Whether the system and environment proxy settings apply. They never
    /// apply to a hub on a loopback host, whatever this says.
    pub use_proxy: bool,
    /// A proxy to route through, standing in for one the system or the
    /// environment would configure; tests must not change either.
    #[cfg(test)]
    pub(crate) test_proxy: Option<std::net::SocketAddr>,
    /// Leaves out the one call that keeps a request to a loopback hub from
    /// a proxy. Only for the test that shows what that call prevents.
    #[cfg(test)]
    pub(crate) without_the_loopback_rule: bool,
    /// Replaces the system's name resolution with one that resolves
    /// nothing and counts how often it was asked. A name then leads
    /// somewhere only through the pin ([`loopback_pin`]), and a test that
    /// uses a name never asks a real resolver.
    #[cfg(test)]
    pub(crate) refusing_resolver: Option<&'static std::sync::atomic::AtomicUsize>,
}

/// A resolver that resolves nothing: see `Transport::refusing_resolver`.
#[cfg(test)]
struct RefusingResolver(&'static std::sync::atomic::AtomicUsize);

#[cfg(test)]
impl reqwest::dns::Resolve for RefusingResolver {
    fn resolve(&self, _name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Box::pin(std::future::ready(Err(
            "no name is resolved in this test".into()
        )))
    }
}

impl Default for Transport {
    fn default() -> Self {
        Self {
            connect_timeout: Duration::from_secs(5),
            timeout: Duration::from_secs(30),
            use_proxy: true,
            #[cfg(test)]
            test_proxy: None,
            #[cfg(test)]
            without_the_loopback_rule: false,
            #[cfg(test)]
            refusing_resolver: None,
        }
    }
}

/// The push endpoint for a hub URL, or `Config` when the policy refuses the
/// URL: `https://` is allowed; `http://` only for a loopback host or with
/// `allow_http`; a URL with credentials, a query or a fragment is refused.
pub fn endpoint(hub_url: &str, allow_http: bool) -> Result<reqwest::Url, PushError> {
    let mut url = reqwest::Url::parse(hub_url.trim()).map_err(|_| PushError::Config)?;
    let host = url.host_str().unwrap_or("");
    if host.is_empty()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(PushError::Config);
    }
    match url.scheme() {
        "https" => {}
        "http" if allow_http || is_loopback_host(host) => {}
        _ => return Err(PushError::Config),
    }
    let path = format!("{}{PUSH_PATH}", url.path().trim_end_matches('/'));
    url.set_path(&path);
    Ok(url)
}

/// Whether `host` (as a URL's parsed host) is this machine: `localhost`, an
/// address in `127.0.0.0/8`, `::1`, or an IPv4-mapped IPv6 address of a
/// loopback IPv4 address (`::ffff:127.0.0.1`). One trailing dot, the root
/// of a fully qualified name, is ignored. Decides both the URL policy and
/// whether a proxy may be used. An address literal cannot lead anywhere
/// else; the name `localhost` is pinned to the loopback addresses by the
/// client ([`loopback_pin`]). No other name is loopback: not
/// `foo.localhost`, not `localhost.evil.example`, and not a name that only
/// looks like it (an internationalized one arrives here as `xn--…`).
pub(crate) fn is_loopback_host(host: &str) -> bool {
    // The parsed host, never a prefix of the URL text: `127.0.0.1.evil.example`
    // and `localhost.evil.example` are domain names. An IPv6 host comes in
    // brackets.
    let host = host.strip_suffix('.').unwrap_or(host);
    let bare = host
        .strip_prefix('[')
        .and_then(|inner| inner.strip_suffix(']'))
        .unwrap_or(host);
    match bare.parse::<IpAddr>() {
        Ok(IpAddr::V4(ip)) => ip.is_loopback(),
        Ok(IpAddr::V6(ip)) => {
            ip.is_loopback() || ip.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
        }
        Err(_) => host.eq_ignore_ascii_case("localhost"),
    }
}

/// The addresses a loopback host that is a name (`localhost`, with or
/// without the trailing dot) is connected to: `127.0.0.1` and `::1`, with
/// port 0 for "the URL's port". `None` for an address literal, which no
/// resolver ever sees, and for a host that is not loopback.
///
/// [`is_loopback_host`] lets a request to such a name carry the token over
/// plain `http://` and past every proxy, on the grounds that it stays on
/// this machine. Where a name leads is the resolver's decision, though (a
/// hosts file, a DNS answer), so the client does not ask it: the name is
/// pinned to these addresses when the client is built.
pub(crate) fn loopback_pin(host: &str) -> Option<[std::net::SocketAddr; 2]> {
    use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr};
    let bare = host.strip_suffix('.').unwrap_or(host);
    if !is_loopback_host(host) || !bare.eq_ignore_ascii_case("localhost") {
        return None;
    }
    Some([
        SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
        SocketAddr::from((Ipv6Addr::LOCALHOST, 0)),
    ])
}

pub struct HubClient {
    http: reqwest::Client,
    endpoint: reqwest::Url,
    authorization: HeaderValue,
}

impl HubClient {
    /// A client for `hub_url` with the default timeouts (connect 5 s, total
    /// 30 s). Fails with `Config` when the URL policy refuses the URL, with
    /// `Unauthorized` when the token is empty or cannot be sent as a header
    /// value.
    pub fn new(hub_url: &str, token: &str, allow_http: bool) -> Result<Self, PushError> {
        Self::with_transport(hub_url, token, allow_http, Transport::default())
    }

    pub fn with_transport(
        hub_url: &str,
        token: &str,
        allow_http: bool,
        transport: Transport,
    ) -> Result<Self, PushError> {
        let endpoint = endpoint(hub_url, allow_http)?;
        let token = token.trim();
        if token.is_empty() {
            return Err(PushError::Unauthorized);
        }
        // A token with a control character cannot be a header value: that
        // is the token's fault, not the URL's.
        let mut authorization = HeaderValue::from_str(&format!("Bearer {token}"))
            .map_err(|_| PushError::Unauthorized)?;
        authorization.set_sensitive(true);
        // A redirect is never followed: it would carry the body to an
        // address the URL policy has not seen.
        let mut builder = reqwest::Client::builder()
            .connect_timeout(transport.connect_timeout)
            .timeout(transport.timeout)
            .redirect(reqwest::redirect::Policy::none());
        // The stand-in for a configured proxy goes in first and without
        // any condition, so that only `no_proxy()` below keeps a request
        // from it.
        #[cfg(test)]
        if let Some(proxy) = transport.test_proxy {
            let proxy =
                reqwest::Proxy::all(format!("http://{proxy}")).map_err(|_| PushError::Config)?;
            builder = builder.proxy(proxy);
        }
        // A hub on this machine is never reached through a proxy: the
        // request carries the bearer token, and a proxy configured for the
        // system or in the environment is somewhere else. `no_proxy()`
        // drops every proxy set so far and the automatic ones.
        let use_proxy = transport.use_proxy && !endpoint.host_str().is_some_and(is_loopback_host);
        #[cfg(test)]
        let use_proxy = use_proxy || transport.without_the_loopback_rule;
        if !use_proxy {
            builder = builder.no_proxy();
        }
        #[cfg(test)]
        if let Some(asked) = transport.refusing_resolver {
            builder = builder.dns_resolver(std::sync::Arc::new(RefusingResolver(asked)));
        }
        // A loopback hub that is named, not numbered, is connected to at
        // the loopback addresses themselves, whatever a resolver would say.
        if let Some(host) = endpoint.host_str() {
            if let Some(pin) = loopback_pin(host) {
                builder = builder.resolve_to_addrs(host, &pin);
            }
        }
        let http = builder.build().map_err(|_| PushError::Config)?;
        Ok(Self {
            http,
            endpoint,
            authorization,
        })
    }

    /// Short timeouts and no proxy: the only client a test may send with.
    #[cfg(test)]
    pub(crate) fn for_test(
        hub_url: &str,
        token: &str,
        allow_http: bool,
    ) -> Result<Self, PushError> {
        Self::with_transport(hub_url, token, allow_http, Transport::for_test())
    }

    pub async fn push(&self, request: &PushRequest) -> Result<PushResponse, PushError> {
        let body = serde_json::to_vec(request).map_err(|_| PushError::Protocol)?;
        self.push_body(body).await
    }

    /// Sends an already serialized [`PushRequest`].
    pub(crate) async fn push_body(&self, body: Vec<u8>) -> Result<PushResponse, PushError> {
        // In this crate's unit tests nothing is ever sent to a host that is
        // not loopback, whatever URL, token or transport a test ends up
        // with. (Other test binaries build the library without this; the
        // tests themselves must only use loopback stubs.)
        #[cfg(test)]
        if !self.endpoint.host_str().is_some_and(is_loopback_host) {
            return Err(PushError::Unreachable);
        }
        let response = self
            .http
            .post(self.endpoint.clone())
            .header(AUTHORIZATION, self.authorization.clone())
            .header("x-rein-action", "1")
            .header(CONTENT_TYPE, "application/json")
            .body(body)
            .send()
            .await
            .map_err(|error| transport_failure(&error))?;
        let status = response.status().as_u16();
        match status {
            200..=299 => {}
            401 => return Err(PushError::Unauthorized),
            403 => return Err(PushError::Forbidden),
            408 | 429 | 500..=599 => return Err(PushError::Unreachable),
            other => return Err(PushError::Status(other)),
        }
        // The declared length is only a shortcut; the running total below
        // is what holds for a body sent without one.
        if response
            .content_length()
            .is_some_and(|declared| declared > MAX_RESPONSE_BYTES as u64)
        {
            return Err(PushError::Protocol);
        }
        let mut response = response;
        let mut bytes: Vec<u8> = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|error| transport_failure(&error))?
        {
            if bytes.len() + chunk.len() > MAX_RESPONSE_BYTES {
                return Err(PushError::Protocol);
            }
            bytes.extend_from_slice(&chunk);
        }
        let answer: PushResponse =
            serde_json::from_slice(&bytes).map_err(|_| PushError::Protocol)?;
        if answer.protocol != HUB_PROTOCOL_VERSION {
            return Err(PushError::Protocol);
        }
        Ok(answer)
    }
}

/// What a request that failed in transport is reported as:
/// [`PushError::Timeout`] when it ran out of the time one request is
/// given after its connection was made, [`PushError::Unreachable`] for
/// everything else, a connection that could not be made in time included.
/// Only the first says something about the size of the request.
fn transport_failure(error: &reqwest::Error) -> PushError {
    if error.is_timeout() && !error.is_connect() {
        PushError::Timeout
    } else {
        PushError::Unreachable
    }
}

#[cfg(test)]
impl Transport {
    pub(crate) fn for_test() -> Self {
        Self {
            connect_timeout: Duration::from_secs(2),
            timeout: Duration::from_secs(5),
            use_proxy: false,
            test_proxy: None,
            without_the_loopback_rule: false,
            refusing_resolver: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hub::protocol::{PushItem, PushStatus};
    use crate::stub_http::StubServer;

    const TOKEN: &str = "test-hub-token-3f2a";

    fn request() -> PushRequest {
        PushRequest {
            protocol: HUB_PROTOCOL_VERSION,
            items: vec![
                PushItem::Withdraw {
                    origin_id: "m1".into(),
                    rev: 7,
                },
                PushItem::Forget {
                    origin_id: "m2".into(),
                    rev: 8,
                },
            ],
        }
    }

    const OK_BODY: &str = r#"{"protocol":1,"results":[
        {"origin_id":"m1","status":"removed"},
        {"origin_id":"m2","status":"rejected","reason":"a reason this build does not know"}]}"#;

    async fn push_to(stub: &StubServer) -> Result<PushResponse, PushError> {
        HubClient::for_test(&stub.url, TOKEN, false)
            .expect("a loopback http URL is allowed")
            .push(&request())
            .await
    }

    #[test]
    fn url_policy() {
        let ok = |url: &str, allow_http: bool| endpoint(url, allow_http).map(|u| u.to_string());
        assert_eq!(
            ok("https://hub.example", false).as_deref(),
            Ok("https://hub.example/api/sync/push")
        );
        assert_eq!(
            ok("https://hub.example/base/", false).as_deref(),
            Ok("https://hub.example/base/api/sync/push"),
            "a base path is kept, without a doubled slash"
        );
        assert_eq!(
            ok("  https://hub.example:8443  ", false).as_deref(),
            Ok("https://hub.example:8443/api/sync/push")
        );
        for loopback in [
            "http://127.0.0.1:8080",
            "http://127.9.9.9",
            "http://localhost:3000",
            "http://LOCALHOST",
            "http://[::1]:9",
        ] {
            assert!(endpoint(loopback, false).is_ok(), "{loopback}");
        }
        for refused in [
            "http://hub.example",
            "http://192.168.1.10:8080",
            "http://127.0.0.1.evil.example",
            "http://localhost.evil.example",
            "http://[::2]",
        ] {
            assert_eq!(
                endpoint(refused, false),
                Err(PushError::Config),
                "{refused}"
            );
            assert!(endpoint(refused, true).is_ok(), "{refused} with allow_http");
        }
        for never in [
            "",
            "hub.example",
            "ftp://hub.example",
            "file:///tmp/x",
            "https://",
            "https://user:pw@hub.example",
            "https://hub.example/?a=1",
            "https://hub.example/#frag",
        ] {
            assert_eq!(endpoint(never, true), Err(PushError::Config), "{never:?}");
        }
    }

    #[test]
    fn loopback_hosts() {
        for loopback in [
            "localhost",
            "LocalHost",
            "localhost.",
            "127.0.0.1",
            "127.0.0.2",
            "127.0.0.1.",
            "[::1]",
            "::1",
            "[::ffff:127.0.0.1]",
            "[::ffff:7f00:1]",
            "::ffff:127.9.9.9",
        ] {
            assert!(is_loopback_host(loopback), "{loopback}");
        }
        for other in [
            "0.0.0.0",
            "[::]",
            "localhost.evil.example",
            "localhost..",
            ".localhost",
            "127.0.0.1.evil.example",
            "192.168.1.10",
            "[::ffff:192.168.1.10]",
            "[::ffff:0.0.0.0]",
            "[::2]",
            "hub.example",
            "",
            ".",
        ] {
            assert!(!is_loopback_host(other), "{other}");
        }
        // Through the URL parser, which is what the policy and the proxy
        // rule see.
        for url in [
            "http://localhost.:8080",
            "http://[::ffff:127.0.0.1]:8080",
            "http://127.0.0.2",
        ] {
            assert!(endpoint(url, false).is_ok(), "{url}");
        }
        for url in ["http://0.0.0.0:8080", "http://localhost.evil.example"] {
            assert_eq!(endpoint(url, false), Err(PushError::Config), "{url}");
        }
    }

    #[test]
    fn a_client_is_only_built_for_an_allowed_url_and_a_usable_token() {
        assert!(HubClient::new("https://hub.example", TOKEN, false).is_ok());
        assert!(matches!(
            HubClient::new("http://hub.example", TOKEN, false),
            Err(PushError::Config)
        ));
        // Built, never used: with `allow_http` the policy lets it through.
        assert!(HubClient::new("http://hub.example", TOKEN, true).is_ok());
        assert!(matches!(
            HubClient::new("https://hub.example", "  ", false),
            Err(PushError::Unauthorized)
        ));
        // A token that cannot be sent is a token problem, not a URL one.
        for unusable in ["line\nbreak", "bell\u{7}", "nul\u{0}"] {
            assert!(matches!(
                HubClient::new("https://hub.example", unusable, false),
                Err(PushError::Unauthorized)
            ));
        }
    }

    #[test]
    fn default_timeouts_are_five_and_thirty_seconds() {
        let t = Transport::default();
        assert_eq!(t.connect_timeout, Duration::from_secs(5));
        assert_eq!(t.timeout, Duration::from_secs(30));
        assert!(t.use_proxy);
        assert!(!Transport::for_test().use_proxy);
    }

    #[tokio::test]
    async fn a_push_carries_the_headers_and_parses_the_answer() {
        let stub = StubServer::start_with(|_| (200, OK_BODY.to_string()));
        let answer = push_to(&stub).await.expect("a parsed answer");
        assert_eq!(answer.protocol, 1);
        assert_eq!(answer.results.len(), 2);
        assert_eq!(answer.results[0].origin_id, "m1");
        assert!(answer.results[0].status == PushStatus::Removed);
        assert!(answer.results[1].status == PushStatus::Rejected);
        assert!(answer.results[1].reason == Some(crate::hub::protocol::RejectReason::Other));

        let seen = stub.requests();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].method, "POST");
        assert_eq!(seen[0].path, "/api/sync/push");
        assert_eq!(
            seen[0].header("authorization"),
            Some(format!("Bearer {TOKEN}").as_str())
        );
        assert_eq!(seen[0].header("x-rein-action"), Some("1"));
        assert_eq!(seen[0].header("content-type"), Some("application/json"));
        let body = seen[0].json();
        assert_eq!(body["protocol"], 1);
        assert_eq!(body["items"][0]["op"], "withdraw");
        assert_eq!(body["items"][0]["origin_id"], "m1");
        assert_eq!(body["items"][0]["rev"], 7);
        assert_eq!(body["items"][1]["op"], "forget");
    }

    #[tokio::test]
    async fn statuses_map_to_errors() {
        for (status, expected) in [
            (401, PushError::Unauthorized),
            (403, PushError::Forbidden),
            (408, PushError::Unreachable),
            (429, PushError::Unreachable),
            (500, PushError::Unreachable),
            (503, PushError::Unreachable),
            (400, PushError::Status(400)),
            (404, PushError::Status(404)),
            (413, PushError::Status(413)),
        ] {
            // The body is a valid answer: only the status decides.
            let stub = StubServer::start_with(move |_| (status, OK_BODY.to_string()));
            assert_eq!(push_to(&stub).await.err(), Some(expected), "HTTP {status}");
            assert_eq!(stub.requests().len(), 1, "HTTP {status}: no retry");
        }
    }

    #[tokio::test]
    async fn a_redirect_status_is_reported_as_it_is() {
        // The stub cannot send a Location header, so this does not show
        // that a redirect is not followed; only that a 3xx is a `Status`.
        let stub = StubServer::start_with(|_| (307, String::new()));
        assert_eq!(push_to(&stub).await.err(), Some(PushError::Status(307)));
        assert_eq!(stub.requests().len(), 1);
    }

    #[tokio::test]
    async fn an_answer_that_is_not_this_protocol_is_a_protocol_error() {
        for body in [
            "<html>gateway</html>",
            "",
            r#"{"results":[]}"#,
            r#"{"protocol":2,"results":[]}"#,
            r#"{"protocol":1,"results":[{"origin_id":"m1","status":"teleported"}]}"#,
        ] {
            let stub = StubServer::start_with(move |_| (200, body.to_string()));
            assert_eq!(
                push_to(&stub).await.err(),
                Some(PushError::Protocol),
                "{body:?}"
            );
        }
    }

    /// A valid answer padded with whitespace to exactly `len` bytes.
    fn padded_answer(len: usize) -> String {
        let mut body = OK_BODY.to_string();
        assert!(body.len() < len);
        body.push_str(&" ".repeat(len - body.len()));
        body
    }

    #[tokio::test]
    async fn an_answer_of_exactly_the_size_limit_is_read() {
        let stub = StubServer::start_with(|_| (200, padded_answer(MAX_RESPONSE_BYTES)));
        let answer = push_to(&stub).await.expect("a body at the limit is read");
        assert_eq!(answer.results.len(), 2);
    }

    #[tokio::test]
    async fn an_answer_past_the_size_limit_is_a_protocol_error() {
        // The body is a valid answer: only its size decides.
        let stub = StubServer::start_with(|_| (200, padded_answer(MAX_RESPONSE_BYTES + 1)));
        assert_eq!(push_to(&stub).await.err(), Some(PushError::Protocol));
        assert_eq!(stub.requests().len(), 1, "no retry");
    }

    #[tokio::test]
    async fn a_hub_on_a_loopback_host_is_never_reached_through_a_proxy() {
        // A proxy is configured and proxies are allowed, as on a machine
        // with HTTP_PROXY set. The bearer token must not go to it. The
        // test proxy is handed to the client builder whatever the settings
        // say, so the only thing that keeps the request from it is the
        // `no_proxy()` call for a loopback hub: without that call this
        // test fails.
        let hub = StubServer::start_with(|_| (200, OK_BODY.to_string()));
        let proxy = StubServer::start_with(|_| (200, OK_BODY.to_string()));
        let proxy_addr: std::net::SocketAddr =
            proxy.url.trim_start_matches("http://").parse().unwrap();
        let port = hub.url.rsplit(':').next().unwrap();
        for url in [
            hub.url.clone(),
            format!("http://localhost:{port}"),
            format!("http://[::ffff:127.0.0.1]:{port}"),
        ] {
            let transport = Transport {
                use_proxy: true,
                test_proxy: Some(proxy_addr),
                ..Transport::for_test()
            };
            let before = hub.requests().len();
            let client = HubClient::with_transport(&url, TOKEN, false, transport).unwrap();
            let answer = client.push(&request()).await;
            assert!(
                proxy.requests().is_empty(),
                "{url}: the proxy saw a request: {:?}",
                proxy
                    .requests()
                    .first()
                    .map(|r| r.header("authorization").is_some())
            );
            // Not every machine routes the mapped form to the stub; what
            // matters for it is that the proxy saw nothing. (The dotted
            // `localhost.` has a test of its own, which also shows that no
            // resolver is asked for it:
            // `a_hub_named_localhost_is_reached_through_the_pin_and_no_resolver`.)
            if url == hub.url || url == format!("http://localhost:{port}") {
                assert!(answer.is_ok(), "{url}");
                assert_eq!(hub.requests().len(), before + 1, "{url}: sent directly");
            }
        }
        // With proxies switched off the test proxy is dropped as well.
        let transport = Transport {
            test_proxy: Some(proxy_addr),
            ..Transport::for_test()
        };
        let client = HubClient::with_transport(&hub.url, TOKEN, false, transport).unwrap();
        assert!(client.push(&request()).await.is_ok());
        assert!(proxy.requests().is_empty());

        // The control: the same proxy, the same hub, the same settings, and
        // only the `no_proxy()` call left out. Now the stand-in proxy gets
        // the request, token and all, and the hub gets nothing. So the
        // empty list above is the call's doing, not a proxy that was never
        // in the way.
        let before = hub.requests().len();
        let transport = Transport {
            use_proxy: true,
            test_proxy: Some(proxy_addr),
            without_the_loopback_rule: true,
            ..Transport::for_test()
        };
        let client = HubClient::with_transport(&hub.url, TOKEN, false, transport).unwrap();
        assert!(client.push(&request()).await.is_ok(), "the proxy answers");
        let through_proxy = proxy.requests();
        assert_eq!(through_proxy.len(), 1, "the proxy received the request");
        assert!(
            through_proxy[0].path.ends_with("/api/sync/push"),
            "the push request itself"
        );
        assert_eq!(
            through_proxy[0].header("authorization"),
            Some(format!("Bearer {TOKEN}").as_str()),
            "with the token: this is what the rule prevents"
        );
        assert_eq!(hub.requests().len(), before, "and the hub saw nothing");
    }

    /// The wiring of the pin: the client is built the way a push builds
    /// it, except that name resolution is replaced by a resolver that
    /// resolves nothing and counts its calls. A hub named `localhost` or
    /// `localhost.` is reached all the same, so it is the pin that leads
    /// to the stub, and the resolver is never asked. Without the
    /// `resolve_to_addrs` call in `with_transport` the request fails and
    /// the resolver was asked once.
    #[tokio::test]
    async fn a_hub_named_localhost_is_reached_through_the_pin_and_no_resolver() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let hub = StubServer::start_with(|_| (200, OK_BODY.to_string()));
        let port = hub.url.rsplit(':').next().unwrap();
        for name in ["localhost.", "localhost", "LocalHost."] {
            let asked: &'static AtomicUsize = Box::leak(Box::new(AtomicUsize::new(0)));
            let transport = Transport {
                refusing_resolver: Some(asked),
                ..Transport::for_test()
            };
            let url = format!("http://{name}:{port}");
            let before = hub.requests().len();
            let client = HubClient::with_transport(&url, TOKEN, false, transport).unwrap();
            let answer = client.push(&request()).await;
            assert!(answer.is_ok(), "{name}: {:?}", answer.err());
            assert_eq!(hub.requests().len(), before + 1, "{name}: the stub got it");
            assert_eq!(asked.load(Ordering::SeqCst), 0, "{name}: no resolver");
        }

        // The control: that resolver refuses whatever it is asked, and
        // counts it.
        let asked: &'static AtomicUsize = Box::leak(Box::new(AtomicUsize::new(0)));
        let resolver = RefusingResolver(asked);
        use reqwest::dns::Resolve;
        let name: reqwest::dns::Name = "localhost.".parse().unwrap();
        assert!(resolver.resolve(name).await.is_err());
        assert_eq!(asked.load(Ordering::SeqCst), 1);
    }

    /// What the URL parser makes of a host is what the policy, the proxy
    /// rule and the connection see. Nothing here is resolved or connected
    /// to.
    #[test]
    fn odd_spellings_of_a_host_through_the_url_parser() {
        // (URL, the parsed host, loopback?)
        let cases: [(&str, &str, bool); 16] = [
            ("http://127.1", "127.0.0.1", true),
            ("http://0x7f.0.0.1", "127.0.0.1", true),
            ("http://0x7f.1", "127.0.0.1", true),
            ("http://2130706433", "127.0.0.1", true),
            ("http://017700000001", "127.0.0.1", true),
            ("http://127.0.0.1.", "127.0.0.1", true),
            ("http://\u{ff11}\u{ff12}\u{ff17}.0.0.1", "127.0.0.1", true),
            ("http://LOCALHOST", "localhost", true),
            ("http://localhost.", "localhost.", true),
            // Fullwidth letters: IDNA maps them to ASCII.
            (
                "http://\u{ff4c}\u{ff4f}\u{ff43}\u{ff41}\u{ff4c}\u{ff48}\u{ff4f}\u{ff53}\u{ff54}",
                "localhost",
                true,
            ),
            ("http://[::1]", "[::1]", true),
            ("http://[::ffff:7f00:1]", "[::ffff:7f00:1]", true),
            ("http://[0:0:0:0:0:ffff:127.0.0.1]", "[::ffff:7f00:1]", true),
            ("http://foo.localhost", "foo.localhost", false),
            (
                "http://localhost.evil.example",
                "localhost.evil.example",
                false,
            ),
            // Cyrillic `о` and `с`: another name, kept as punycode.
            ("http://l\u{43e}\u{441}alhost", "xn--lalhost-9ig1a", false),
        ];
        for (url, host, loopback) in cases {
            let parsed = reqwest::Url::parse(url).unwrap();
            let parsed_host = parsed.host_str().unwrap();
            assert_eq!(parsed_host, host, "{url}");
            assert_eq!(is_loopback_host(parsed_host), loopback, "{url}");
            assert_eq!(endpoint(url, false).is_ok(), loopback, "{url}: plain http");
            // A loopback host is either an address literal, which no
            // resolver sees, or a name that is pinned to this machine.
            let literal = parsed_host
                .trim_matches(|c| c == '[' || c == ']')
                .parse::<IpAddr>()
                .is_ok();
            assert_eq!(
                loopback_pin(parsed_host).is_some(),
                loopback && !literal,
                "{url}: {parsed_host}"
            );
        }
        for (name, pinned) in [
            ("localhost", true),
            ("localhost.", true),
            ("LocalHost", true),
        ] {
            let pin = loopback_pin(name);
            assert_eq!(pin.is_some(), pinned, "{name}");
            for addr in pin.unwrap() {
                assert!(addr.ip().is_loopback(), "{name}: {addr}");
                assert_eq!(addr.port(), 0, "the port is the URL's");
            }
        }
        for other in [
            "hub.example",
            "127.0.0.1",
            "[::1]",
            "0.0.0.0",
            "localhost..",
            "",
        ] {
            assert!(loopback_pin(other).is_none(), "{other}");
        }
    }

    /// The guard in `push_body`: a unit test cannot send to another host
    /// even with a usable token and the production transport. It answers at
    /// once, without a lookup or a connection.
    #[tokio::test]
    async fn a_unit_test_cannot_send_to_a_host_that_is_not_loopback() {
        for url in [
            "https://hub.example",
            "https://192.0.2.1",
            "http://[2001:db8::1]",
        ] {
            let client = HubClient::new(url, TOKEN, true).unwrap();
            let started = std::time::Instant::now();
            assert_eq!(
                client.push(&request()).await.err(),
                Some(PushError::Unreachable),
                "{url}"
            );
            assert!(started.elapsed() < Duration::from_millis(500), "{url}");
        }
    }

    /// A name resolver that never answers: the connection is never made.
    struct HangingResolver;

    impl reqwest::dns::Resolve for HangingResolver {
        fn resolve(&self, _name: reqwest::dns::Name) -> reqwest::dns::Resolving {
            Box::pin(std::future::pending())
        }
    }

    /// A connection that cannot be made within its own timeout is a
    /// timeout to reqwest too, and is not the kind that says a request
    /// was too large for the link: it is `Unreachable`. Nothing is sent;
    /// the name is never resolved.
    #[tokio::test]
    async fn a_connection_that_cannot_be_made_in_time_is_unreachable_not_a_timeout() {
        let http = reqwest::Client::builder()
            .no_proxy()
            .dns_resolver(std::sync::Arc::new(HangingResolver))
            .connect_timeout(Duration::from_millis(100))
            .timeout(Duration::from_secs(20))
            .build()
            .unwrap();
        let error = http
            .post("http://hub.invalid/api/sync/push")
            .body(Vec::new())
            .send()
            .await
            .expect_err("the name is never resolved");
        assert!(error.is_timeout() && error.is_connect(), "{error:?}");
        assert_eq!(transport_failure(&error), PushError::Unreachable);
    }

    #[tokio::test]
    async fn a_refused_connection_is_unreachable() {
        // Port 1 is never what a stub of another test gets: those bind
        // port 0, which is answered from the ephemeral range.
        let url = "http://127.0.0.1:1";
        let client = HubClient::for_test(url, TOKEN, false).unwrap();
        assert_eq!(
            client.push(&request()).await.err(),
            Some(PushError::Unreachable)
        );
    }

    #[tokio::test]
    async fn a_hub_that_answers_too_late_is_a_timeout() {
        let stub = StubServer::start_with(|_| {
            std::thread::sleep(Duration::from_millis(1500));
            (200, OK_BODY.to_string())
        });
        let transport = Transport {
            connect_timeout: Duration::from_millis(500),
            timeout: Duration::from_millis(200),
            ..Transport::for_test()
        };
        let client = HubClient::with_transport(&stub.url, TOKEN, false, transport).unwrap();
        let started = std::time::Instant::now();
        assert_eq!(
            client.push(&request()).await.err(),
            Some(PushError::Timeout)
        );
        assert!(started.elapsed() < Duration::from_millis(1200));
    }
}
