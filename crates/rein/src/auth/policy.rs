#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthPolicy {
    LoopbackOnly,
    BearerRequired,
    OAuth,
    Public,
}

impl AuthPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LoopbackOnly => "loopback_only",
            Self::BearerRequired => "bearer_required",
            Self::OAuth => "oauth",
            Self::Public => "public",
        }
    }

    pub fn evaluate_http(&self, ctx: &HttpAuthContext<'_>) -> AuthDecision {
        if matches!(self, Self::OAuth)
            && (ctx.path.starts_with("/oauth/")
                || (ctx.method == hyper::Method::GET && is_oauth_metadata_endpoint(ctx.path)))
        {
            return AuthDecision::OAuthEndpoint;
        }
        if ctx.method == hyper::Method::DELETE && ctx.path == "/api/session" {
            return AuthDecision::Allow;
        }
        // A device of this hub pushing: every policy takes it, from any
        // peer. The flag counts for that one request only; without it the
        // policy's own rule decides, and the handler still wants a device.
        if ctx.device_token_valid && is_device_push(ctx.method, ctx.path) {
            return AuthDecision::Allow;
        }
        // The GUI's static pages need no token, but only for the reads a
        // browser sends. Any other method, `CONNECT` included, falls to the
        // policy's own rule.
        if ctx.gui_enabled
            && (ctx.method == hyper::Method::GET || ctx.method == hyper::Method::HEAD)
            && ctx.path.starts_with('/')
            && !ctx.path.starts_with("/api/")
            && !ctx.path.starts_with("/mcp")
        {
            return AuthDecision::Allow;
        }

        match self {
            Self::Public => AuthDecision::Allow,
            Self::LoopbackOnly => {
                if ctx.request_host_is_loopback {
                    AuthDecision::Allow
                } else {
                    AuthDecision::Deny(hyper::StatusCode::UNAUTHORIZED)
                }
            }
            Self::BearerRequired => {
                if ctx
                    .rein_http_token
                    .is_some_and(|expected| request_has_valid_static_bearer(ctx.headers, expected))
                {
                    AuthDecision::Allow
                } else {
                    AuthDecision::Deny(hyper::StatusCode::UNAUTHORIZED)
                }
            }
            Self::OAuth => {
                if ctx.oauth_bearer_valid
                    || (ctx.path.starts_with("/api/")
                        && ctx.rein_http_token.is_some_and(|expected| {
                            request_has_valid_static_bearer(ctx.headers, expected)
                        }))
                {
                    AuthDecision::Allow
                } else {
                    AuthDecision::Deny(hyper::StatusCode::UNAUTHORIZED)
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthDecision {
    Allow,
    Deny(hyper::StatusCode),
    OAuthEndpoint,
}

pub struct HttpAuthContext<'a> {
    pub method: &'a hyper::Method,
    pub path: &'a str,
    pub gui_enabled: bool,
    pub headers: &'a hyper::HeaderMap,
    pub request_host_is_loopback: bool,
    pub rein_http_token: Option<&'a str>,
    pub oauth_bearer_valid: bool,
    /// The request carries the token of a device of this hub (see
    /// [`is_device_push`]). The caller sets it for a device push only.
    pub device_token_valid: bool,
}

/// The one path a device token opens, after `/v1` was rewritten to `/api`.
pub const DEVICE_PUSH_PATH: &str = "/api/sync/push";

/// Whether this is the request a device pushes with: `POST` to exactly
/// [`DEVICE_PUSH_PATH`].
pub fn is_device_push(method: &hyper::Method, path: &str) -> bool {
    method == hyper::Method::POST && path == DEVICE_PUSH_PATH
}

pub fn is_oauth_endpoint(path: &str) -> bool {
    path.starts_with("/oauth/") || is_oauth_metadata_endpoint(path)
}

pub fn is_oauth_metadata_endpoint(path: &str) -> bool {
    path == "/.well-known/oauth-authorization-server"
        || path == "/.well-known/oauth-protected-resource"
        || path.starts_with("/.well-known/oauth-protected-resource/")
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

pub fn request_has_valid_static_bearer(headers: &hyper::HeaderMap, expected: &str) -> bool {
    let auth_header = headers
        .get(hyper::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let token_header = headers
        .get("x-rein-token")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let expected_str = format!("Bearer {expected}");
    constant_time_eq(auth_header, &expected_str)
        || constant_time_eq(token_header, expected)
        || cookie_values(headers, "rein_http_token")
            .iter()
            .any(|value| constant_time_eq(value, expected))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers_with_bearer(token: &str) -> hyper::HeaderMap {
        let mut headers = hyper::HeaderMap::new();
        headers.insert(
            hyper::header::AUTHORIZATION,
            hyper::header::HeaderValue::from_str(&format!("Bearer {token}")).unwrap(),
        );
        headers
    }

    #[test]
    fn loopback_only_allows_loopback_without_bearer_even_when_token_exists() {
        let headers = hyper::HeaderMap::new();
        let ctx = HttpAuthContext {
            method: &hyper::Method::POST,
            path: "/mcp",
            gui_enabled: false,
            headers: &headers,
            request_host_is_loopback: true,
            rein_http_token: Some("secret"),
            oauth_bearer_valid: false,
            device_token_valid: false,
        };

        assert_eq!(
            AuthPolicy::LoopbackOnly.evaluate_http(&ctx),
            AuthDecision::Allow
        );
    }

    #[test]
    fn loopback_only_denies_non_loopback_even_with_bearer_token() {
        let headers = headers_with_bearer("secret");
        let ctx = HttpAuthContext {
            method: &hyper::Method::POST,
            path: "/mcp",
            gui_enabled: false,
            headers: &headers,
            request_host_is_loopback: false,
            rein_http_token: Some("secret"),
            oauth_bearer_valid: false,
            device_token_valid: false,
        };

        assert_eq!(
            AuthPolicy::LoopbackOnly.evaluate_http(&ctx),
            AuthDecision::Deny(hyper::StatusCode::UNAUTHORIZED)
        );
    }

    #[test]
    fn bearer_required_accepts_matching_rein_http_token() {
        let headers = headers_with_bearer("secret");
        let ctx = HttpAuthContext {
            method: &hyper::Method::POST,
            path: "/mcp",
            gui_enabled: false,
            headers: &headers,
            request_host_is_loopback: false,
            rein_http_token: Some("secret"),
            oauth_bearer_valid: false,
            device_token_valid: false,
        };

        assert_eq!(
            AuthPolicy::BearerRequired.evaluate_http(&ctx),
            AuthDecision::Allow
        );
    }

    #[test]
    fn static_bearer_accepts_matching_cookie_when_stale_duplicate_precedes_it() {
        let mut headers = hyper::HeaderMap::new();
        headers.insert(
            hyper::header::COOKIE,
            hyper::header::HeaderValue::from_static(
                "rein_http_token=stale; theme=dark; rein_http_token=secret",
            ),
        );

        assert!(request_has_valid_static_bearer(&headers, "secret"));
    }

    #[test]
    fn public_policy_allows_http_requests() {
        let headers = hyper::HeaderMap::new();
        let ctx = HttpAuthContext {
            method: &hyper::Method::POST,
            path: "/mcp",
            gui_enabled: false,
            headers: &headers,
            request_host_is_loopback: false,
            rein_http_token: None,
            oauth_bearer_valid: false,
            device_token_valid: false,
        };

        assert_eq!(AuthPolicy::Public.evaluate_http(&ctx), AuthDecision::Allow);
    }

    #[test]
    fn oauth_policy_allows_metadata_and_oauth_endpoints_without_bearer() {
        for path in [
            "/.well-known/oauth-authorization-server",
            "/.well-known/oauth-protected-resource",
            "/.well-known/oauth-protected-resource/mcp",
            "/oauth/register",
            "/oauth/authorize",
        ] {
            let headers = hyper::HeaderMap::new();
            let ctx = HttpAuthContext {
                method: &hyper::Method::GET,
                path,
                gui_enabled: false,
                headers: &headers,
                request_host_is_loopback: false,
                rein_http_token: None,
                oauth_bearer_valid: false,
                device_token_valid: false,
            };

            assert_eq!(
                AuthPolicy::OAuth.evaluate_http(&ctx),
                AuthDecision::OAuthEndpoint
            );
        }
    }

    #[test]
    fn oauth_policy_rejects_static_owner_token_for_protected_mcp() {
        let headers = headers_with_bearer("owner-secret");
        let ctx = HttpAuthContext {
            method: &hyper::Method::POST,
            path: "/mcp",
            gui_enabled: false,
            headers: &headers,
            request_host_is_loopback: false,
            rein_http_token: Some("owner-secret"),
            oauth_bearer_valid: false,
            device_token_valid: false,
        };

        assert_eq!(
            AuthPolicy::OAuth.evaluate_http(&ctx),
            AuthDecision::Deny(hyper::StatusCode::UNAUTHORIZED)
        );
    }

    #[test]
    fn oauth_policy_allows_static_owner_token_for_gui_api_routes() {
        let headers = headers_with_bearer("owner-secret");
        let ctx = HttpAuthContext {
            method: &hyper::Method::GET,
            path: "/api/memories",
            gui_enabled: true,
            headers: &headers,
            request_host_is_loopback: false,
            rein_http_token: Some("owner-secret"),
            oauth_bearer_valid: false,
            device_token_valid: false,
        };

        assert_eq!(AuthPolicy::OAuth.evaluate_http(&ctx), AuthDecision::Allow);
    }

    #[test]
    fn oauth_policy_keeps_owner_api_routes_behind_static_owner_token() {
        for (method, path) in [
            (hyper::Method::POST, "/api/session"),
            (hyper::Method::GET, "/api/oauth/clients"),
            (hyper::Method::POST, "/api/oauth/clients/client-1/revoke"),
        ] {
            let missing = hyper::HeaderMap::new();
            let missing_ctx = HttpAuthContext {
                method: &method,
                path,
                gui_enabled: false,
                headers: &missing,
                request_host_is_loopback: false,
                rein_http_token: Some("owner-secret"),
                oauth_bearer_valid: false,
                device_token_valid: false,
            };
            assert_eq!(
                AuthPolicy::OAuth.evaluate_http(&missing_ctx),
                AuthDecision::Deny(hyper::StatusCode::UNAUTHORIZED)
            );

            let headers = headers_with_bearer("owner-secret");
            let ok_ctx = HttpAuthContext {
                method: &method,
                path,
                gui_enabled: false,
                headers: &headers,
                request_host_is_loopback: false,
                rein_http_token: Some("owner-secret"),
                oauth_bearer_valid: false,
                device_token_valid: false,
            };

            assert_eq!(
                AuthPolicy::OAuth.evaluate_http(&ok_ctx),
                AuthDecision::Allow
            );
        }
    }

    #[test]
    fn non_oauth_policies_do_not_bypass_oauth_paths() {
        let headers = hyper::HeaderMap::new();
        let ctx = HttpAuthContext {
            method: &hyper::Method::POST,
            path: "/oauth/register",
            gui_enabled: false,
            headers: &headers,
            request_host_is_loopback: false,
            rein_http_token: None,
            oauth_bearer_valid: false,
            device_token_valid: false,
        };

        assert_eq!(
            AuthPolicy::BearerRequired.evaluate_http(&ctx),
            AuthDecision::Deny(hyper::StatusCode::UNAUTHORIZED)
        );
    }

    #[test]
    fn oauth_policy_does_not_bypass_unknown_or_wrong_method_well_known_paths() {
        let headers = hyper::HeaderMap::new();
        let unknown = HttpAuthContext {
            method: &hyper::Method::POST,
            path: "/.well-known/oauth-anything",
            gui_enabled: false,
            headers: &headers,
            request_host_is_loopback: false,
            rein_http_token: None,
            oauth_bearer_valid: false,
            device_token_valid: false,
        };

        assert_eq!(
            AuthPolicy::OAuth.evaluate_http(&unknown),
            AuthDecision::Deny(hyper::StatusCode::UNAUTHORIZED)
        );

        let wrong_method = HttpAuthContext {
            method: &hyper::Method::POST,
            path: "/.well-known/oauth-authorization-server",
            gui_enabled: false,
            headers: &headers,
            request_host_is_loopback: false,
            rein_http_token: None,
            oauth_bearer_valid: false,
            device_token_valid: false,
        };

        assert_eq!(
            AuthPolicy::OAuth.evaluate_http(&wrong_method),
            AuthDecision::Deny(hyper::StatusCode::UNAUTHORIZED)
        );
    }

    const POLICIES: [AuthPolicy; 4] = [
        AuthPolicy::LoopbackOnly,
        AuthPolicy::BearerRequired,
        AuthPolicy::OAuth,
        AuthPolicy::Public,
    ];

    fn decide(
        policy: AuthPolicy,
        method: &hyper::Method,
        path: &str,
        gui_enabled: bool,
        device_token_valid: bool,
    ) -> AuthDecision {
        let headers = hyper::HeaderMap::new();
        policy.evaluate_http(&HttpAuthContext {
            method,
            path,
            gui_enabled,
            headers: &headers,
            request_host_is_loopback: false,
            rein_http_token: Some("secret"),
            oauth_bearer_valid: false,
            device_token_valid,
        })
    }

    #[test]
    fn a_device_push_is_post_to_exactly_the_push_path() {
        assert!(is_device_push(&hyper::Method::POST, "/api/sync/push"));
        for (method, path) in [
            (hyper::Method::GET, "/api/sync/push"),
            (hyper::Method::PUT, "/api/sync/push"),
            (hyper::Method::DELETE, "/api/sync/push"),
            (hyper::Method::OPTIONS, "/api/sync/push"),
            (hyper::Method::POST, "/api/sync/push/"),
            (hyper::Method::POST, "/api/sync/push/x"),
            (hyper::Method::POST, "/api/sync/pushx"),
            (hyper::Method::POST, "/api/sync/other"),
            (hyper::Method::POST, "/api/sync"),
            (hyper::Method::POST, "/API/sync/push"),
            (hyper::Method::POST, "/v1/sync/push"),
            (hyper::Method::POST, "//api/sync/push"),
            (hyper::Method::POST, "/api/sync/push%2F"),
            (hyper::Method::POST, "/mcp"),
        ] {
            assert!(!is_device_push(&method, path), "{method} {path}");
        }
    }

    #[test]
    fn a_valid_device_token_opens_the_push_under_every_policy() {
        for policy in POLICIES {
            assert_eq!(
                decide(policy, &hyper::Method::POST, "/api/sync/push", false, true),
                AuthDecision::Allow,
                "{policy:?}"
            );
        }
        // Without it the policy's own rule decides.
        for (policy, expected) in [
            (
                AuthPolicy::LoopbackOnly,
                AuthDecision::Deny(hyper::StatusCode::UNAUTHORIZED),
            ),
            (
                AuthPolicy::BearerRequired,
                AuthDecision::Deny(hyper::StatusCode::UNAUTHORIZED),
            ),
            (
                AuthPolicy::OAuth,
                AuthDecision::Deny(hyper::StatusCode::UNAUTHORIZED),
            ),
            (AuthPolicy::Public, AuthDecision::Allow),
        ] {
            assert_eq!(
                decide(policy, &hyper::Method::POST, "/api/sync/push", false, false),
                expected,
                "{policy:?}"
            );
        }
    }

    /// The flag opens the device push and nothing else: set on any other
    /// request it changes no decision.
    #[test]
    fn the_device_flag_changes_no_decision_for_any_other_request() {
        for policy in POLICIES {
            for gui_enabled in [false, true] {
                for (method, path) in [
                    (hyper::Method::GET, "/api/sync/push"),
                    (hyper::Method::POST, "/api/sync/push/"),
                    (hyper::Method::POST, "/api/sync/other"),
                    (hyper::Method::GET, "/api/memories"),
                    (hyper::Method::POST, "/api/feedback"),
                    (hyper::Method::POST, "/api/providers/reveal"),
                    (hyper::Method::POST, "/mcp"),
                    (hyper::Method::GET, "/mcp"),
                    (hyper::Method::GET, "/"),
                    (hyper::Method::GET, "/assets/index.js"),
                    (hyper::Method::POST, "/oauth/token"),
                ] {
                    assert_eq!(
                        decide(policy, &method, path, gui_enabled, true),
                        decide(policy, &method, path, gui_enabled, false),
                        "{policy:?} {method} {path} gui={gui_enabled}"
                    );
                }
            }
            for (method, path) in [
                (hyper::Method::GET, "/api/memories"),
                (hyper::Method::POST, "/mcp"),
                (hyper::Method::GET, "/"),
            ] {
                if policy != AuthPolicy::Public {
                    assert_eq!(
                        decide(policy, &method, path, false, true),
                        AuthDecision::Deny(hyper::StatusCode::UNAUTHORIZED),
                        "{policy:?} {method} {path}"
                    );
                }
            }
        }
    }

    #[test]
    fn gui_bypass_covers_only_browser_reads_of_origin_form_paths() {
        let headers = hyper::HeaderMap::new();
        let ctx = |method: &'static hyper::Method, path: &'static str| HttpAuthContext {
            method,
            path,
            gui_enabled: true,
            headers: &headers,
            request_host_is_loopback: false,
            rein_http_token: Some("owner-secret"),
            oauth_bearer_valid: false,
            device_token_valid: false,
        };
        static GET: hyper::Method = hyper::Method::GET;
        static HEAD: hyper::Method = hyper::Method::HEAD;
        static POST: hyper::Method = hyper::Method::POST;
        static CONNECT: hyper::Method = hyper::Method::CONNECT;
        for policy in [AuthPolicy::BearerRequired, AuthPolicy::OAuth] {
            assert_eq!(policy.evaluate_http(&ctx(&GET, "/")), AuthDecision::Allow);
            assert_eq!(
                policy.evaluate_http(&ctx(&HEAD, "/graph")),
                AuthDecision::Allow
            );
            assert_eq!(
                policy.evaluate_http(&ctx(&CONNECT, "")),
                AuthDecision::Deny(hyper::StatusCode::UNAUTHORIZED)
            );
            assert_eq!(
                policy.evaluate_http(&ctx(&POST, "/")),
                AuthDecision::Deny(hyper::StatusCode::UNAUTHORIZED)
            );
        }
    }
}
