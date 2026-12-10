use super::*;
use crate::hub::server::devices;
use crate::hub::server::ROLE_SERVER;
use crate::hub::state;
use crate::mcp::rest::{handle_api_request, BoxedResponse, PushDevice};
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::header::{HeaderName, HeaderValue, AUTHORIZATION, COOKIE};
use hyper::{Method, Request, StatusCode};
use serde_json::{json, Value};

const POLICIES: [AuthPolicy; 4] = [
    AuthPolicy::LoopbackOnly,
    AuthPolicy::BearerRequired,
    AuthPolicy::OAuth,
    AuthPolicy::Public,
];
const OWNER: &str = "owner-token-TESTVALUE-3f2a";
const UNAUTHORIZED_BODY: &str = r#"{"error":"unauthorized"}"#;

/// A hub database on a file, with one active device and one revoked.
struct Hub {
    _dir: tempfile::TempDir,
    config: ReinConfig,
    device_id: String,
    token: String,
    revoked_token: String,
}

fn config_at(dir: &tempfile::TempDir) -> ReinConfig {
    let mut config = ReinConfig::default();
    config.database.path = dir.path().join("hub.db").to_string_lossy().into_owned();
    config.hooks.buffer_dir = dir.path().join("buffer").to_string_lossy().into_owned();
    config.embedding.provider = "none".to_string();
    config.query_expansion.provider = "none".to_string();
    config.sync.supermemory_enabled = false;
    config.sync.auto_memory_enabled = false;
    config
}

fn hub() -> Hub {
    let dir = tempfile::TempDir::new().unwrap();
    let config = config_at(&dir);
    let store = config.open_store().unwrap();
    state::set(store.conn(), state::KEY_ROLE, ROLE_SERVER).unwrap();
    let added = devices::add(&store, "laptop").unwrap();
    let revoked = devices::add(&store, "gone").unwrap();
    devices::revoke(&store, "gone").unwrap();
    Hub {
        _dir: dir,
        config,
        device_id: added.device_id,
        token: added.token,
        revoked_token: revoked.token,
    }
}

/// A token of the right form that no device has.
fn unknown_token() -> String {
    use base64::Engine as _;
    format!(
        "rhd_{}",
        base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([7u8; 32])
    )
}

fn upsert(origin_id: &str, rev: u64, content: &str) -> Value {
    json!({
        "op": "upsert",
        "origin_id": origin_id,
        "rev": rev,
        "content_hash": "ignored",
        "supersedes": [],
        "topic": "notes",
        "summary": "a summary",
        "content": content,
        "keywords": ["k"],
        "importance": "medium",
        "layer": "LTM",
        "source": "manual",
        "created_at": "2026-03-02T10:00:00+00:00",
        "updated_at": "2026-03-02T10:00:00+00:00",
        "contributors": [{
            "agent": "codex", "project": "app", "origin": "local",
            "first_seen": "2026-03-02T10:00:00+00:00",
            "last_seen": "2026-03-02T10:00:00+00:00"
        }]
    })
}

fn push_body(items: Vec<Value>) -> Vec<u8> {
    serde_json::to_vec(&json!({ "protocol": 1, "items": items })).unwrap()
}

type Headers<'a> = &'a [(&'a str, String)];

fn request(
    method: Method,
    path: &str,
    headers: Headers<'_>,
    body: Vec<u8>,
) -> Request<Full<Bytes>> {
    let mut req = Request::builder()
        .method(method)
        .uri(path)
        .body(Full::new(Bytes::from(body)))
        .unwrap();
    for (name, value) in headers {
        req.headers_mut().append(
            HeaderName::from_bytes(name.as_bytes()).unwrap(),
            HeaderValue::from_str(value).unwrap(),
        );
    }
    req
}

fn bearer(token: &str) -> (&'static str, String) {
    ("authorization", format!("Bearer {token}"))
}

fn marker() -> (&'static str, String) {
    ("x-rein-action", "1".to_string())
}

/// What the server would answer, as far as these tests look.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Served {
    /// The auth policy denied the request.
    Denied(StatusCode),
    /// The `public` policy's block of remote REST mutations.
    PublicBlocked,
    /// The REST layer answered.
    Rest(StatusCode, String, Option<String>),
    /// The request went on to the MCP service or the GUI.
    PassedOn,
}

impl Served {
    fn status(&self) -> StatusCode {
        match self {
            Served::Denied(status) | Served::Rest(status, _, _) => *status,
            Served::PublicBlocked => StatusCode::FORBIDDEN,
            Served::PassedOn => StatusCode::OK,
        }
    }
    fn json(&self) -> Value {
        match self {
            Served::Rest(_, body, _) => serde_json::from_str(body).unwrap(),
            other => panic!("no REST answer: {other:?}"),
        }
    }
}

async fn answer(response: BoxedResponse) -> Served {
    let status = response.status();
    let cache = response
        .headers()
        .get(hyper::header::CACHE_CONTROL)
        .map(|value| value.to_str().unwrap().to_string());
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    Served::Rest(status, String::from_utf8(bytes.to_vec()).unwrap(), cache)
}

/// The steps of `run_http` these tests are about, in its order: the `/v1`
/// rewrite, [`pre_dispatch`], the 503 of a failed lookup, the policy's
/// denial, the device handed on,
/// the `public` block, the REST layer.
async fn serve(
    policy: AuthPolicy,
    config: &ReinConfig,
    loopback: bool,
    mut req: Request<Full<Bytes>>,
) -> (Served, PreDispatch) {
    crate::mcp::server::normalize_versioned_api_path(&mut req);
    let path = req.uri().path().to_string();
    let method = req.method().clone();
    let pre = pre_dispatch(
        policy,
        config,
        &Incoming {
            method: &method,
            path: &path,
            headers: req.headers(),
            gui_enabled: false,
            request_host_is_loopback: loopback,
            rein_http_token: Some(OWNER),
        },
    )
    .await;
    pre.attach(&mut req);
    let served = match pre.decision {
        _ if pre.device_lookup_failed => answer(crate::mcp::rest::push_unavailable()).await,
        _ if pre.device_push_refused => answer(crate::mcp::rest::push_unauthorized()).await,
        AuthDecision::Deny(status) => Served::Denied(status),
        _ if !path.starts_with("/api/") => Served::PassedOn,
        _ if pre.public_mutation_blocked => Served::PublicBlocked,
        _ => answer(handle_api_request(req, config).await).await,
    };
    (served, pre)
}

fn uploads(config: &ReinConfig) -> Vec<(String, String, i64, String)> {
    let store = config.open_store().unwrap();
    let mut stmt = store
        .conn()
        .prepare("SELECT device_id, origin_id, rev, state FROM hub_uploads ORDER BY origin_id")
        .unwrap();
    let rows = stmt
        .query_map([], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
        })
        .unwrap()
        .map(|row| row.unwrap())
        .collect();
    rows
}

fn last_push_at(hub: &Hub) -> Option<String> {
    let store = hub.config.open_store().unwrap();
    devices::list(&store)
        .unwrap()
        .into_iter()
        .find(|device| device.device_id == hub.device_id)
        .unwrap()
        .last_push_at
}

// ── the gate ───────────────────────────────────────────────────────────

#[tokio::test(flavor = "multi_thread")]
async fn the_gate_reads_the_token_from_the_authorization_header_of_a_push_only() {
    let hub = hub();
    let gate = async |method: Method, path: &str, headers: Headers<'_>| {
        let req = request(method, path, headers, Vec::new());
        device_push_gate(&hub.config, req.method(), req.uri().path(), req.headers()).await
    };
    assert_eq!(
        gate(Method::POST, "/api/sync/push", &[bearer(&hub.token)]).await,
        DevicePush::Device(hub.device_id.clone())
    );
    // Any other request: the token is not looked at.
    for (method, path) in [
        (Method::GET, "/api/sync/push"),
        (Method::POST, "/api/sync/push/"),
        (Method::POST, "/api/sync/other"),
        (Method::POST, "/v1/sync/push"),
        (Method::GET, "/api/memories"),
        (Method::POST, "/api/feedback"),
        (Method::POST, "/mcp"),
        (Method::GET, "/"),
    ] {
        assert_eq!(
            gate(method.clone(), path, &[bearer(&hub.token)]).await,
            DevicePush::NotPush,
            "{method} {path}"
        );
    }
    // A push without a device's token in that one header.
    let token = &hub.token;
    let refused: Vec<Vec<(&str, String)>> = vec![
        vec![],
        vec![("authorization", String::new())],
        vec![("authorization", "Bearer ".into())],
        vec![("authorization", token.clone())],
        vec![("authorization", format!("bearer {token}"))],
        vec![("authorization", format!("Basic {token}"))],
        vec![("authorization", format!("Bearer  {token}"))],
        vec![("authorization", format!("Bearer {token} "))],
        vec![("authorization", format!("Bearer {token}, Bearer {token}"))],
        vec![bearer(token), bearer(token)],
        vec![bearer(token), bearer(&unknown_token())],
        vec![("x-rein-token", token.clone())],
        vec![("cookie", format!("rein_http_token={token}"))],
        vec![("cookie", format!("authorization=Bearer {token}"))],
        vec![("proxy-authorization", format!("Bearer {token}"))],
        vec![("x-authorization", format!("Bearer {token}"))],
        vec![
            ("authorization", "Basic dXNlcjpwYXNz".into()),
            ("x-rein-token", token.clone()),
        ],
        vec![bearer(&unknown_token())],
        vec![bearer(&hub.revoked_token)],
        vec![bearer(OWNER)],
        vec![bearer(&"x".repeat(600))],
        vec![
            bearer(&unknown_token()),
            ("x-rein-token", token.clone()),
            ("cookie", format!("rein_http_token={token}")),
        ],
    ];
    for headers in &refused {
        assert_eq!(
            gate(Method::POST, "/api/sync/push", headers).await,
            DevicePush::Refused,
            "{:?}",
            headers.iter().map(|(name, _)| *name).collect::<Vec<_>>()
        );
    }
    // The header's own name is case-insensitive, as every header's is.
    assert_eq!(
        gate(
            Method::POST,
            "/api/sync/push",
            &[("Authorization", format!("Bearer {token}"))]
        )
        .await,
        DevicePush::Device(hub.device_id.clone())
    );
    // A database that cannot be opened: the token was not looked at.
    let mut broken = hub.config.clone();
    broken.database.path = hub
        ._dir
        .path()
        .join("no-such-dir/hub.db")
        .to_string_lossy()
        .into_owned();
    let req = request(Method::POST, "/api/sync/push", &[bearer(token)], Vec::new());
    assert_eq!(
        device_push_gate(&broken, req.method(), req.uri().path(), req.headers()).await,
        DevicePush::Unavailable
    );
}

/// The device the handler sees is the one this decision named, whatever
/// the request object carried before.
#[tokio::test(flavor = "multi_thread")]
async fn attach_hands_on_the_resolved_device_and_nothing_else() {
    let hub = hub();
    for (headers, expected) in [
        (
            vec![bearer(&hub.token)],
            Some(PushDevice(hub.device_id.clone())),
        ),
        (vec![bearer(&unknown_token())], None),
        (vec![], None),
    ] {
        let mut req = request(Method::POST, "/api/sync/push", &headers, Vec::new());
        req.extensions_mut()
            .insert(PushDevice("someone-else".to_string()));
        let (_, pre) = serve(
            AuthPolicy::LoopbackOnly,
            &hub.config,
            false,
            request(Method::POST, "/api/sync/push", &headers, Vec::new()),
        )
        .await;
        pre.attach(&mut req);
        assert_eq!(req.extensions().get::<PushDevice>(), expected.as_ref());
    }
}

// ── policy × credential ────────────────────────────────────────────────

#[tokio::test(flavor = "multi_thread")]
async fn a_device_token_opens_the_push_under_every_policy_from_a_remote_peer() {
    for policy in POLICIES {
        let hub = hub();
        for (n, path) in ["/api/sync/push", "/v1/sync/push"].into_iter().enumerate() {
            let origin = format!("o{n}");
            // What the body says about a device is not read.
            let mut item = upsert(&origin, 1, &format!("fact {n}"));
            item["device_id"] = json!("someone-else");
            let body = serde_json::to_vec(&json!({
                "protocol": 1,
                "device_id": "someone-else",
                "device": "gone",
                "items": [item]
            }))
            .unwrap();
            let (served, pre) = serve(
                policy,
                &hub.config,
                false,
                request(Method::POST, path, &[bearer(&hub.token), marker()], body),
            )
            .await;
            assert_eq!(
                served.status(),
                StatusCode::OK,
                "{policy:?} {path}: {served:?}"
            );
            assert_eq!(pre.device.as_deref(), Some(hub.device_id.as_str()));
            assert!(!pre.device_push_refused);
            let Served::Rest(_, _, cache) = &served else {
                panic!("{served:?}")
            };
            assert_eq!(cache.as_deref(), Some("no-store"));
            assert_eq!(
                served.json(),
                json!({
                    "protocol": 1,
                    "results": [{
                        "origin_id": origin, "status": "stored", "reason": null,
                        "rev": 1, "not_removed": []
                    }]
                }),
                "{policy:?} {path}"
            );
        }
        assert_eq!(
            uploads(&hub.config),
            [
                (
                    hub.device_id.clone(),
                    "o0".to_string(),
                    1,
                    "held".to_string()
                ),
                (
                    hub.device_id.clone(),
                    "o1".to_string(),
                    1,
                    "held".to_string()
                ),
            ],
            "{policy:?}"
        );
        assert!(last_push_at(&hub).is_some(), "{policy:?}");
        // From a loopback peer too.
        let (served, _) = serve(
            policy,
            &hub.config,
            true,
            request(
                Method::POST,
                "/api/sync/push",
                &[bearer(&hub.token), marker()],
                push_body(vec![upsert("o0", 1, "fact 0")]),
            ),
        )
        .await;
        assert_eq!(served.status(), StatusCode::OK, "{policy:?}");
        assert_eq!(served.json()["results"][0]["status"], "stale");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_device_token_opens_nothing_but_the_push() {
    for policy in POLICIES {
        let hub = hub();
        for (method, path) in [
            (Method::GET, "/api/sync/push"),
            (Method::PUT, "/api/sync/push"),
            (Method::POST, "/api/sync/other"),
            (Method::POST, "/api/sync/push/"),
            (Method::POST, "/v1/sync/push/"),
            (Method::GET, "/api/memories"),
            (Method::GET, "/v1/memories"),
            (Method::GET, "/api/stats"),
            (Method::POST, "/api/feedback"),
            (Method::POST, "/api/providers/reveal"),
            (Method::POST, "/mcp"),
            (Method::GET, "/mcp"),
            (Method::GET, "/"),
            (Method::GET, "/assets/index.js"),
        ] {
            let with_token = serve(
                policy,
                &hub.config,
                false,
                request(
                    method.clone(),
                    path,
                    &[
                        bearer(&hub.token),
                        ("x-rein-token", hub.token.clone()),
                        ("cookie", format!("rein_http_token={}", hub.token)),
                        marker(),
                    ],
                    b"{}".to_vec(),
                ),
            )
            .await;
            let without = serve(
                policy,
                &hub.config,
                false,
                request(method.clone(), path, &[marker()], b"{}".to_vec()),
            )
            .await;
            assert_eq!(with_token.1.device, None, "{policy:?} {method} {path}");
            assert!(!with_token.1.device_push_refused);
            // The token changes nothing about what the caller gets (a
            // body the REST layer wrote may carry the time).
            let outcome = |(served, pre): &(Served, PreDispatch)| match served {
                Served::Rest(status, _, _) => {
                    (Served::Rest(*status, String::new(), None), pre.clone())
                }
                other => (other.clone(), pre.clone()),
            };
            assert_eq!(
                outcome(&with_token),
                outcome(&without),
                "{policy:?} {method} {path}: the device token made a difference"
            );
            if policy != AuthPolicy::Public {
                assert_eq!(
                    with_token.0,
                    Served::Denied(StatusCode::UNAUTHORIZED),
                    "{policy:?} {method} {path}"
                );
            } else if method != Method::GET && !path.starts_with("/mcp") {
                assert_eq!(with_token.0, Served::PublicBlocked, "{method} {path}");
            }
        }
        assert!(uploads(&hub.config).is_empty());
        assert_eq!(last_push_at(&hub), None);
    }
}

/// Every way to arrive at the push without a device: what the caller gets
/// is the one JSON 401 of the push, under every policy and from any peer,
/// and nothing is received.
#[tokio::test(flavor = "multi_thread")]
async fn without_a_device_token_the_push_receives_nothing() {
    let handler_refuses = Served::Rest(
        StatusCode::UNAUTHORIZED,
        UNAUTHORIZED_BODY.to_string(),
        Some("no-store".to_string()),
    );
    for policy in POLICIES {
        let hub = hub();
        let token = &hub.token;
        let credentials: Vec<(&str, Vec<(&str, String)>)> = vec![
            ("none", vec![]),
            ("unknown", vec![bearer(&unknown_token())]),
            ("revoked", vec![bearer(&hub.revoked_token)]),
            ("malformed", vec![bearer("rhd_not-a-token")]),
            (
                "in a cookie",
                vec![("cookie", format!("rein_http_token={token}"))],
            ),
            ("in x-rein-token", vec![("x-rein-token", token.clone())]),
            ("owner in authorization", vec![bearer(OWNER)]),
            (
                "owner in x-rein-token",
                vec![("x-rein-token", OWNER.to_string())],
            ),
            (
                "owner in a cookie",
                vec![("cookie", format!("rein_http_token={OWNER}"))],
            ),
        ];
        for (name, headers) in &credentials {
            for loopback in [false, true] {
                let mut headers = headers.clone();
                headers.push(marker());
                let (served, pre) = serve(
                    policy,
                    &hub.config,
                    loopback,
                    request(
                        Method::POST,
                        "/api/sync/push",
                        &headers,
                        push_body(vec![upsert("o1", 1, "a fact")]),
                    ),
                )
                .await;
                // The same answer whatever the policy, the peer and the
                // credential that is not a device's.
                let expected = &handler_refuses;
                assert_eq!(&served, expected, "{policy:?} {name} loopback={loopback}");
                assert_eq!(pre.device, None);
                assert!(pre.device_push_refused, "{policy:?} {name}");
            }
        }
        assert!(uploads(&hub.config).is_empty(), "{policy:?}");
        assert_eq!(last_push_at(&hub), None);
    }
}

/// A revoked token and one no device ever had are told apart by nothing.
#[tokio::test(flavor = "multi_thread")]
async fn a_revoked_token_is_answered_like_an_unknown_one() {
    for policy in POLICIES {
        for loopback in [false, true] {
            let hub = hub();
            let mut answers = Vec::new();
            for token in [hub.revoked_token.clone(), unknown_token(), String::new()] {
                let (served, pre) = serve(
                    policy,
                    &hub.config,
                    loopback,
                    request(
                        Method::POST,
                        "/api/sync/push",
                        &[bearer(&token), marker()],
                        push_body(vec![]),
                    ),
                )
                .await;
                assert!(matches!(
                    served.status(),
                    StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN
                ));
                answers.push((served, pre));
            }
            assert_eq!(answers[0], answers[1], "{policy:?} loopback={loopback}");
            assert_eq!(answers[0], answers[2], "{policy:?} loopback={loopback}");
        }
    }
}

/// An OAuth access token that opens `/mcp` is not looked at for a device
/// push: the bearer there is a device token or nothing.
#[tokio::test(flavor = "multi_thread")]
async fn the_oauth_bearer_check_is_skipped_for_a_device_push() {
    use crate::auth::oauth::store as oauth;
    let hub = hub();
    let store = hub.config.open_store().unwrap();
    let client = oauth::register_client(
        store.conn(),
        oauth::RegisterClientInput {
            client_name: "a client".to_string(),
            redirect_uris: vec!["https://client.example/callback".to_string()],
            grant_types: vec!["authorization_code".to_string()],
            token_endpoint_auth_method: "none".to_string(),
        },
    )
    .unwrap();
    let key = oauth::current_signing_key(store.conn()).unwrap();
    let now = chrono::Utc::now().timestamp();
    let jti = ulid::Ulid::new().to_string();
    let access_token = crate::auth::oauth::jwt::sign_access_token(
        &key.kid,
        &key.secret_hex,
        &client.client_id,
        &jti,
        now,
        3600,
    )
    .unwrap();
    oauth::insert_grant(
        store.conn(),
        oauth::InsertGrantInput {
            client_id: client.client_id,
            access_token_jti: jti,
            access_expires_at: now + 3600,
            refresh_token: "refresh-TESTVALUE-3f2a".to_string(),
            refresh_expires_at: now + 86_400,
        },
    )
    .unwrap();
    drop(store);

    let mut headers = hyper::HeaderMap::new();
    headers.insert(
        AUTHORIZATION,
        HeaderValue::from_str(&format!("Bearer {access_token}")).unwrap(),
    );
    headers.insert(COOKIE, HeaderValue::from_static("a=b"));
    let decide = async |path: &'static str| {
        pre_dispatch(
            AuthPolicy::OAuth,
            &hub.config,
            &Incoming {
                method: &Method::POST,
                path,
                headers: &headers,
                gui_enabled: false,
                request_host_is_loopback: false,
                rein_http_token: None,
            },
        )
        .await
    };
    let mcp = decide("/mcp").await;
    assert_eq!(
        mcp.decision,
        AuthDecision::Allow,
        "the bearer is a valid one"
    );
    assert!(!mcp.device_push_refused);
    let push = decide("/api/sync/push").await;
    assert_eq!(push.decision, AuthDecision::Deny(StatusCode::UNAUTHORIZED));
    assert!(push.device_push_refused);
    assert_eq!(push.device, None);
}

// ── the handler ────────────────────────────────────────────────────────

fn as_device(mut req: Request<Full<Bytes>>, device_id: &str) -> Request<Full<Bytes>> {
    req.extensions_mut()
        .insert(PushDevice(device_id.to_string()));
    req
}

async fn handle(config: &ReinConfig, req: Request<Full<Bytes>>) -> Served {
    answer(handle_api_request(req, config).await).await
}

#[tokio::test(flavor = "multi_thread")]
async fn the_handler_checks_the_device_then_the_marker_then_the_body_then_the_role() {
    let hub = hub();
    let config = &hub.config;
    let good = || push_body(vec![upsert("o1", 1, "a fact")]);
    let post = |headers: Headers<'_>, body: Vec<u8>| {
        request(Method::POST, "/api/sync/push", headers, body)
    };
    let unauthorized = Served::Rest(
        StatusCode::UNAUTHORIZED,
        UNAUTHORIZED_BODY.to_string(),
        Some("no-store".to_string()),
    );

    // No device: 401, whatever else is wrong or right with the request.
    let huge = vec![b' '; 2 * 1024 * 1024];
    for (name, headers, body) in [
        ("a good request", vec![marker()], good()),
        (
            "with the device's token",
            vec![marker(), bearer(&hub.token)],
            good(),
        ),
        (
            "with the owner token",
            vec![marker(), bearer(OWNER)],
            good(),
        ),
        ("no marker", vec![], good()),
        ("bad json", vec![marker()], b"{".to_vec()),
        (
            "another protocol",
            vec![marker()],
            br#"{"protocol":2,"items":[]}"#.to_vec(),
        ),
        ("too large", vec![marker()], huge.clone()),
        (
            "a device named in a header",
            vec![marker(), ("x-rein-device", hub.device_id.clone())],
            good(),
        ),
    ] {
        assert_eq!(
            handle(config, post(&headers, body)).await,
            unauthorized,
            "{name}"
        );
    }
    assert!(uploads(config).is_empty());

    // A device, no marker: 403, before the body is looked at.
    for body in [good(), b"{".to_vec(), huge.clone()] {
        for headers in [vec![], vec![("x-rein-action", "0".to_string())]] {
            let served = handle(
                config,
                as_device(post(&headers, body.clone()), &hub.device_id),
            )
            .await;
            assert_eq!(served.status(), StatusCode::FORBIDDEN);
        }
    }

    // Too large: 413, as for every REST body.
    let served = handle(config, as_device(post(&[marker()], huge), &hub.device_id)).await;
    assert_eq!(served.status(), StatusCode::PAYLOAD_TOO_LARGE);

    // A body that is not a push request of protocol 1: 400, a fixed text.
    let mut wrong_item = upsert("o1", 1, "SENTINEL-TEXT");
    wrong_item["rev"] = json!("one");
    for (name, body) in [
        ("empty", Vec::new()),
        ("not json", b"{".to_vec()),
        ("not an object", b"[]".to_vec()),
        ("no items", br#"{"protocol":1}"#.to_vec()),
        ("no protocol", br#"{"items":[]}"#.to_vec()),
        ("an item of the wrong shape", push_body(vec![wrong_item])),
        (
            "an unknown op",
            br#"{"protocol":1,"items":[{"op":"purge","origin_id":"o","rev":1}]}"#.to_vec(),
        ),
        ("protocol 2", br#"{"protocol":2,"items":[]}"#.to_vec()),
        ("protocol 0", br#"{"protocol":0,"items":[]}"#.to_vec()),
    ] {
        let served = handle(config, as_device(post(&[marker()], body), &hub.device_id)).await;
        assert_eq!(served.status(), StatusCode::BAD_REQUEST, "{name}");
        let Served::Rest(_, text, _) = &served else {
            panic!()
        };
        assert!(
            !text.contains("SENTINEL") && !text.contains("line"),
            "{name}: {text}"
        );
    }
    assert!(uploads(config).is_empty());
    assert_eq!(last_push_at(&hub), None, "a refused push is not a push");

    // An empty push is a push.
    let served = handle(
        config,
        as_device(post(&[marker()], push_body(vec![])), &hub.device_id),
    )
    .await;
    assert_eq!(served.status(), StatusCode::OK);
    assert_eq!(served.json(), json!({ "protocol": 1, "results": [] }));
    assert!(last_push_at(&hub).is_some());

    // Per-item results, in item order.
    let mut invalid = upsert("o3", 3, "x");
    invalid["importance"] = json!("urgent");
    let items = vec![
        upsert("o1", 1, "a fact"),
        upsert("o2", 2, "another fact"),
        invalid,
        json!({ "op": "withdraw", "origin_id": "o2", "rev": 4 }),
        json!({ "op": "forget", "origin_id": "o9", "rev": 5 }),
        upsert("o1", 1, "a fact"),
    ];
    let served = handle(
        config,
        as_device(post(&[marker()], push_body(items)), &hub.device_id),
    )
    .await;
    assert_eq!(served.status(), StatusCode::OK);
    let results = served.json()["results"].clone();
    let statuses: Vec<(String, String)> = results
        .as_array()
        .unwrap()
        .iter()
        .map(|result| {
            (
                result["origin_id"].as_str().unwrap().to_string(),
                result["status"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    let expected: Vec<(String, String)> = [
        ("o1", "stored"),
        ("o2", "stored"),
        ("o3", "rejected"),
        ("o2", "removed"),
        ("o9", "removed"),
        ("o1", "stale"),
    ]
    .into_iter()
    .map(|(id, status)| (id.to_string(), status.to_string()))
    .collect();
    assert_eq!(statuses, expected);
    assert_eq!(results[2]["reason"], "invalid");
    assert_eq!(
        uploads(config),
        [
            (
                hub.device_id.clone(),
                "o1".to_string(),
                1,
                "held".to_string()
            ),
            (
                hub.device_id.clone(),
                "o2".to_string(),
                4,
                "withdrawn".to_string()
            ),
            (
                hub.device_id.clone(),
                "o9".to_string(),
                5,
                "forgotten".to_string()
            ),
        ]
    );
}

/// "Not a hub" and "tables missing" are told to a device only: without one
/// the answer is the same 401 on every database.
#[tokio::test(flavor = "multi_thread")]
async fn a_database_that_cannot_receive_answers_503_to_a_device_and_401_to_anyone_else() {
    let unauthorized = Served::Rest(
        StatusCode::UNAUTHORIZED,
        UNAUTHORIZED_BODY.to_string(),
        Some("no-store".to_string()),
    );
    let good = || push_body(vec![upsert("o1", 1, "a fact")]);

    // Not a hub at all.
    let dir = tempfile::TempDir::new().unwrap();
    let config = config_at(&dir);
    drop(config.open_store().unwrap());
    let post = |headers: Headers<'_>| request(Method::POST, "/api/sync/push", headers, good());
    assert_eq!(handle(&config, post(&[marker()])).await, unauthorized);
    assert_eq!(
        handle(&config, post(&[marker(), bearer(&unknown_token())])).await,
        unauthorized
    );
    for policy in POLICIES {
        let (served, pre) = serve(
            policy,
            &config,
            true,
            post(&[marker(), bearer(&unknown_token())]),
        )
        .await;
        assert_eq!(served.status(), StatusCode::UNAUTHORIZED, "{policy:?}");
        assert!(pre.device_push_refused);
    }
    let served = handle(&config, as_device(post(&[marker()]), "some-device")).await;
    assert_eq!(served.status(), StatusCode::SERVICE_UNAVAILABLE);
    let store = config.open_store().unwrap();
    assert!(!crate::hub::server::is_hub(store.conn()).unwrap());
    let count: i64 = store
        .conn()
        .query_row("SELECT COUNT(*) FROM hub_uploads", [], |row| row.get(0))
        .unwrap();
    assert_eq!(count, 0);
    drop(store);

    // A hub that lost a server table: a real token gets 503, others 401.
    for table in [
        "hub_uploads",
        "hub_upload_contributors",
        "hub_groups",
        "hub_audit",
    ] {
        let hub = hub();
        hub.config
            .open_store()
            .unwrap()
            .conn()
            .execute_batch(&format!("DROP TABLE {table}"))
            .unwrap();
        for policy in POLICIES {
            let (served, _) = serve(
                policy,
                &hub.config,
                false,
                post(&[marker(), bearer(&hub.token)]),
            )
            .await;
            assert_eq!(
                served.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "{policy:?} {table}"
            );
            let Served::Rest(_, body, _) = &served else {
                panic!()
            };
            assert!(!body.contains(table), "{body}");
        }
        assert_eq!(
            handle(&hub.config, post(&[marker(), bearer(&unknown_token())])).await,
            unauthorized,
            "{table}"
        );
        assert_eq!(last_push_at(&hub), None, "{table}");
    }
    // Without `hub_devices` no token can be looked up: 503 for every
    // token of the form (`a_lookup_that_fails_answers_the_same_503…`).
    let hub = hub();
    hub.config
        .open_store()
        .unwrap()
        .conn()
        .execute_batch("DROP TABLE hub_devices")
        .unwrap();
    for policy in POLICIES {
        let (served, pre) = serve(
            policy,
            &hub.config,
            true,
            post(&[marker(), bearer(&hub.token)]),
        )
        .await;
        assert_eq!(
            served.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "{policy:?}"
        );
        assert!(pre.device_lookup_failed && !pre.device_push_refused);
    }
}

/// A first upload of 500 items and an edit of all of them are each
/// answered far inside the 30 seconds a device waits, through the whole
/// path below the socket.
#[tokio::test(flavor = "multi_thread")]
async fn five_hundred_items_are_answered_well_inside_the_device_timeout() {
    let hub = hub();
    let items = |rev: u64, tail: &str| -> Vec<Value> {
        (0..500u64)
            .map(|n| {
                upsert(
                    &format!("o{n}"),
                    rev + n,
                    &format!("fact number {n} {tail}"),
                )
            })
            .collect()
    };
    for (name, rev, tail) in [("first upload", 1, "walrus"), ("edit", 1000, "giraffe")] {
        let body = push_body(items(rev, tail));
        assert!(
            body.len() < crate::hub::push::MAX_REQUEST_BYTES,
            "{}",
            body.len()
        );
        let started = Instant::now();
        let (served, _) = serve(
            AuthPolicy::BearerRequired,
            &hub.config,
            false,
            request(
                Method::POST,
                "/v1/sync/push",
                &[bearer(&hub.token), marker()],
                body,
            ),
        )
        .await;
        let took = started.elapsed();
        eprintln!("{name}: 500 items answered in {took:?}");
        assert_eq!(served.status(), StatusCode::OK, "{name}");
        let results = served.json()["results"].clone();
        assert_eq!(results.as_array().unwrap().len(), 500, "{name}");
        assert!(results
            .as_array()
            .unwrap()
            .iter()
            .all(|result| result["status"] == "stored"));
        assert!(took < Duration::from_secs(15), "{name}: {took:?}");
    }
    let held = uploads(&hub.config);
    assert_eq!(held.len(), 500);
    assert!(held
        .iter()
        .all(|row| row.0 == hub.device_id && row.3 == "held"));
}

// ── the failure log ────────────────────────────────────────────────────

#[test]
fn refused_pushes_are_reported_once_per_peer_and_window_with_a_count() {
    let log = FailureLog::default();
    let start = Instant::now();
    let second = Duration::from_secs(1);
    // The first refusal is reported; the rest of the window is counted.
    assert_eq!(log.record("203.0.113.7", start), Some(Due::Peer(1)));
    for n in 1..1000u32 {
        assert_eq!(log.record("203.0.113.7", start + second * (n % 599)), None);
    }
    // Another peer has its own line.
    assert_eq!(
        log.record("203.0.113.8", start + second),
        Some(Due::Peer(1))
    );
    assert_eq!(
        log.record("203.0.113.7", start + FAILURE_WINDOW - second),
        None
    );
    // After the window: one line, with what was counted since the last.
    assert_eq!(
        log.record("203.0.113.7", start + FAILURE_WINDOW),
        Some(Due::Peer(1001))
    );
    assert_eq!(
        log.record("203.0.113.7", start + FAILURE_WINDOW + second),
        None
    );
    assert_eq!(
        log.record("203.0.113.7", start + FAILURE_WINDOW * 2 + second),
        Some(Due::Peer(2))
    );
    assert_eq!(log.tracked(), 2);
}

/// The peers there is no room for are counted together, and that
/// count is reported once per window like a peer's.
#[test]
fn the_failure_log_holds_a_bounded_number_of_peers_and_counts_the_rest_as_one() {
    let log = FailureLog::default();
    let start = Instant::now();
    let second = Duration::from_secs(1);
    for n in 0..MAX_FAILURE_KEYS {
        assert_eq!(log.record(&format!("peer-{n}"), start), Some(Due::Peer(1)));
    }
    assert_eq!(log.tracked(), MAX_FAILURE_KEYS);
    // Full: the first refusal of a peer without a place is reported for
    // all such peers, the next ones are counted.
    assert_eq!(log.record("new-0", start + second), Some(Due::Others(1)));
    for n in 1..100 {
        assert_eq!(log.record(&format!("new-{n}"), start + second), None);
    }
    assert_eq!(log.record("peer-0", start + second * 2), None);
    assert_eq!(log.tracked(), MAX_FAILURE_KEYS);
    // A window after that line, while the map is still full of peers that
    // were refused again later: one line with what was counted.
    for n in 0..MAX_FAILURE_KEYS {
        assert_eq!(
            log.record(&format!("peer-{n}"), start + FAILURE_WINDOW),
            Some(Due::Peer(if n == 0 { 2 } else { 1 }))
        );
    }
    assert_eq!(
        log.record("new-100", start + FAILURE_WINDOW + second),
        Some(Due::Others(100))
    );
    assert_eq!(log.tracked(), MAX_FAILURE_KEYS);
    // Peers whose window passed make room.
    let later = start + FAILURE_WINDOW * 2;
    assert_eq!(log.record("new-0", later), Some(Due::Peer(1)));
    assert_eq!(log.tracked(), 1);
    // A peer that was dropped with a count starts again.
    assert_eq!(log.record("peer-0", later), Some(Due::Peer(1)));
}

/// Peers that are dropped to make room take no count with them: what was
/// counted for them since their last line is handed back, to be reported.
#[test]
fn the_refusals_of_dropped_peers_are_reported_when_they_are_dropped() {
    let log = FailureLog::default();
    let start = Instant::now();
    for n in 0..MAX_FAILURE_KEYS {
        assert_eq!(log.record(&format!("peer-{n}"), start), Some(Due::Peer(1)));
    }
    // Refused again inside their window: counted, no line.
    for _ in 0..3 {
        assert_eq!(log.record("peer-0", start + Duration::from_secs(1)), None);
    }
    assert_eq!(log.record("peer-1", start + Duration::from_secs(1)), None);
    // A window later a new peer finds the map full: the old ones go, and
    // their four refusals without a line are handed back with the new
    // peer's first.
    let later = start + FAILURE_WINDOW;
    assert_eq!(log.record_all("new", later), (Some(Due::Peer(1)), 4));
    assert_eq!(log.tracked(), 1);
    assert_eq!(log.record_all("newer", later), (Some(Due::Peer(1)), 0));
}

/// Runs `body` and returns what it logged at every level.
fn logged<T>(body: impl FnOnce() -> T) -> (T, String) {
    let captured = crate::hub::tests::Captured::default();
    let capture = tracing::Dispatch::new(
        tracing_subscriber::fmt()
            .with_max_level(tracing::Level::TRACE)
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

#[test]
fn many_refused_pushes_write_one_line_without_token_name_or_address() {
    let log = FailureLog::default();
    let start = Instant::now();
    let ((), text) = logged(|| {
        for n in 0..500u64 {
            log.note("203.0.113.7", start + Duration::from_millis(n));
        }
    });
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 1, "{text}");
    assert!(lines[0].contains("WARN"), "{text}");
    assert!(lines[0].contains("failures=1"), "{text}");
    assert!(!text.contains("203.0.113"), "{text}");
    let ((), text) = logged(|| log.note("203.0.113.7", start + FAILURE_WINDOW));
    assert_eq!(text.lines().count(), 1, "{text}");
    assert!(text.contains("failures=500"), "{text}");
    assert!(!text.contains("203.0.113"), "{text}");
}

/// The whole path logs neither the token, the device's name, the header
/// nor the peer, at any level, for a refused push and for a received one.
#[tokio::test(flavor = "multi_thread")]
async fn nothing_on_the_push_path_logs_a_token_a_name_or_the_request() {
    let hub = hub();
    let captured = crate::hub::tests::Captured::default();
    let capture = tracing::Dispatch::new(
        tracing_subscriber::fmt()
            .with_max_level(tracing::Level::TRACE)
            .with_ansi(false)
            .with_writer(captured.clone())
            .finish(),
    );
    let _second = tracing::Dispatch::new(tracing_subscriber::registry());
    let unknown = unknown_token();
    {
        let _guard = tracing::dispatcher::set_default(&capture);
        // Counted the way the server counts, with its own key rule.
        let failures = FailureLog::default();
        for token in [
            hub.token.clone(),
            hub.revoked_token.clone(),
            unknown.clone(),
        ] {
            let req = request(
                Method::POST,
                "/api/sync/push",
                &[
                    bearer(&token),
                    marker(),
                    ("x-forwarded-for", "203.0.113.7".into()),
                ],
                push_body(vec![upsert("o1", 1, "SENTINEL-TEXT of a fact")]),
            );
            let key = crate::mcp::server::registration_rate_limit_key(
                "127.0.0.1".parse().unwrap(),
                req.headers(),
            );
            assert_eq!(key, "203.0.113.7");
            // `block_in_place` keeps the handler on this thread, where the
            // capturing dispatcher is the default.
            let (served, pre) = serve(AuthPolicy::BearerRequired, &hub.config, false, req).await;
            if pre.device_push_refused {
                failures.note(&key, Instant::now());
            } else {
                assert_eq!(served.status(), StatusCode::OK);
            }
        }
    }
    let text = String::from_utf8(captured.0.lock().unwrap().clone()).unwrap();
    assert_eq!(text.matches("WARN").count(), 1, "{text}");
    for secret in [
        hub.token.as_str(),
        hub.token.strip_prefix("rhd_").unwrap(),
        hub.revoked_token.as_str(),
        unknown.as_str(),
        "Bearer",
        "laptop",
        "gone",
        "203.0.113",
        "SENTINEL",
        hub.device_id.as_str(),
    ] {
        assert!(!text.contains(secret), "{secret:?} in: {text}");
    }
}

// ── a token that cannot be checked ─────────────────────────────────────

const UNAVAILABLE_BODY: &str = r#"{"error":"this server cannot receive a push now"}"#;

fn unavailable() -> Served {
    Served::Rest(
        StatusCode::SERVICE_UNAVAILABLE,
        UNAVAILABLE_BODY.to_string(),
        Some("no-store".to_string()),
    )
}

fn post_push(headers: Headers<'_>) -> Request<Full<Bytes>> {
    request(
        Method::POST,
        "/api/sync/push",
        headers,
        push_body(vec![upsert("o1", 1, "a fact")]),
    )
}

/// A database that cannot be opened cannot say whose a token is: a push
/// that carries something of a device token's form is answered 503, so the
/// device retries instead of reporting a token that may be fine. A push
/// without such a token is refused as ever, and the database is not asked.
#[tokio::test(flavor = "multi_thread")]
async fn a_database_that_cannot_be_opened_answers_503_to_a_token_and_401_without_one() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut config = config_at(&dir);
    // A directory is no database file.
    config.database.path = dir.path().to_string_lossy().into_owned();
    assert!(config.open_store().is_err());

    for policy in POLICIES {
        for loopback in [true, false] {
            let case = format!("{policy:?} loopback={loopback}");
            let (served, pre) = serve(
                policy,
                &config,
                loopback,
                post_push(&[marker(), bearer(&unknown_token())]),
            )
            .await;
            assert_eq!(served, unavailable(), "{case}");
            assert!(pre.device_lookup_failed, "{case}");
            assert!(!pre.device_push_refused, "{case}");
            assert_eq!(pre.device, None, "{case}");
            // The marker is not asked for first: nothing about the request
            // changes the answer.
            let (served, _) = serve(
                policy,
                &config,
                loopback,
                post_push(&[bearer(&unknown_token())]),
            )
            .await;
            assert_eq!(served, unavailable(), "{case}");

            for headers in [
                vec![marker()],
                vec![marker(), bearer("not-a-device-token")],
                vec![marker(), bearer(OWNER)],
                vec![
                    marker(),
                    ("cookie", format!("rein_token={}", unknown_token())),
                ],
                vec![marker(), ("x-rein-token", unknown_token())],
            ] {
                let (served, pre) = serve(policy, &config, loopback, post_push(&headers)).await;
                assert!(!pre.device_lookup_failed, "{case} {headers:?}");
                assert_ne!(
                    served.status(),
                    StatusCode::SERVICE_UNAVAILABLE,
                    "{case} {headers:?}"
                );
                assert_eq!(pre.device, None, "{case}");
            }
            // Anything but the push is not looked at by the gate.
            let (_, pre) = serve(
                policy,
                &config,
                loopback,
                request(
                    Method::POST,
                    "/api/sync/other",
                    &[marker(), bearer(&unknown_token())],
                    Vec::new(),
                ),
            )
            .await;
            assert!(
                !pre.device_lookup_failed && !pre.device_push_refused,
                "{case}"
            );
        }
    }
    // Without a token of the form: 401, as on every database.
    let (served, pre) = serve(
        AuthPolicy::LoopbackOnly,
        &config,
        true,
        post_push(&[marker()]),
    )
    .await;
    assert_eq!(served.status(), StatusCode::UNAUTHORIZED);
    assert!(pre.device_push_refused);
}

/// A lookup that fails says nothing about the token, so it is 503 for a
/// device's token, a revoked one and one no device has alike, on a hub and
/// on a database that is none: the answer tells a caller nothing about the
/// role.
#[tokio::test(flavor = "multi_thread")]
async fn a_lookup_that_fails_answers_the_same_503_whatever_the_token_and_the_role() {
    let hub = hub();
    let plain_dir = tempfile::TempDir::new().unwrap();
    let plain = config_at(&plain_dir);
    drop(plain.open_store().unwrap());
    for config in [&hub.config, &plain] {
        config
            .open_store()
            .unwrap()
            .conn()
            .execute_batch("DROP TABLE hub_devices")
            .unwrap();
    }
    for policy in POLICIES {
        for config in [&hub.config, &plain] {
            for token in [&hub.token, &hub.revoked_token, &unknown_token()] {
                let (served, pre) =
                    serve(policy, config, false, post_push(&[marker(), bearer(token)])).await;
                assert_eq!(served, unavailable(), "{policy:?}");
                assert!(pre.device_lookup_failed && !pre.device_push_refused);
            }
            let (served, pre) = serve(policy, config, true, post_push(&[marker()])).await;
            assert_eq!(served.status(), StatusCode::UNAUTHORIZED, "{policy:?}");
            assert!(pre.device_push_refused && !pre.device_lookup_failed);
        }
    }
    assert!(uploads(&plain).is_empty());
}

/// A hub database another connection holds locked: the device's push is
/// answered 503 while the lock is held and received once it is gone.
#[tokio::test(flavor = "multi_thread")]
async fn a_locked_database_answers_503_and_the_same_push_is_received_afterwards() {
    let hub = hub();
    let locker = rusqlite::Connection::open(&hub.config.database.path).unwrap();
    locker
        .execute_batch("PRAGMA locking_mode = EXCLUSIVE; BEGIN EXCLUSIVE;")
        .unwrap();
    let (served, pre) = serve(
        AuthPolicy::BearerRequired,
        &hub.config,
        false,
        post_push(&[marker(), bearer(&hub.token)]),
    )
    .await;
    assert_eq!(served, unavailable());
    assert!(pre.device_lookup_failed && !pre.device_push_refused);
    locker.execute_batch("ROLLBACK").unwrap();
    drop(locker);
    assert!(uploads(&hub.config).is_empty());

    let (served, pre) = serve(
        AuthPolicy::BearerRequired,
        &hub.config,
        false,
        post_push(&[marker(), bearer(&hub.token)]),
    )
    .await;
    assert_eq!(served.status(), StatusCode::OK);
    assert_eq!(pre.device.as_deref(), Some(hub.device_id.as_str()));
    assert_eq!(uploads(&hub.config).len(), 1);
}

/// The gate itself writes no INFO or WARN line for a lookup that fails
/// (the error's text can name the database's path); the server writes one
/// line per peer and window, with a count and nothing else.
#[tokio::test(flavor = "multi_thread")]
async fn a_failed_lookup_is_reported_once_per_peer_and_window_without_a_path_or_token() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut config = config_at(&dir);
    config.database.path = dir.path().to_string_lossy().into_owned();
    let token = unknown_token();
    let captured = crate::hub::tests::Captured::default();
    let capture = tracing::Dispatch::new(
        tracing_subscriber::fmt()
            .with_max_level(tracing::Level::INFO)
            .with_ansi(false)
            .with_writer(captured.clone())
            .finish(),
    );
    let _second = tracing::Dispatch::new(tracing_subscriber::registry());
    {
        let _guard = tracing::dispatcher::set_default(&capture);
        let failures = FailureLog::default();
        let start = Instant::now();
        for n in 0..50u64 {
            let (served, pre) = serve(
                AuthPolicy::LoopbackOnly,
                &config,
                false,
                post_push(&[marker(), bearer(&token)]),
            )
            .await;
            assert_eq!(served, unavailable());
            assert!(pre.device_lookup_failed);
            failures.note_unchecked("203.0.113.7", start + Duration::from_millis(n));
        }
        failures.note_unchecked("203.0.113.7", start + FAILURE_WINDOW);
    }
    let text = String::from_utf8(captured.0.lock().unwrap().clone()).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 2, "{text}");
    assert!(lines.iter().all(|line| line.contains("WARN")), "{text}");
    assert!(lines[0].contains("failures=1"), "{text}");
    assert!(lines[1].contains("failures=50"), "{text}");
    assert!(!text.contains("without a valid device token"), "{text}");
    for secret in [
        token.as_str(),
        "Bearer",
        "203.0.113",
        dir.path().to_str().unwrap(),
    ] {
        assert!(!text.contains(secret), "{secret:?} in: {text}");
    }
}

// ── what a lookup costs ────────────────────────────────────────────────

/// The lookup reads through a connection of its own that is opened
/// read-only and initialises nothing. It takes no migration lock, and a
/// missing hub table that every initialising open recreates stays missing.
#[tokio::test(flavor = "multi_thread")]
async fn the_lookup_opens_read_only_and_initialises_nothing() {
    let hub = hub();
    let db = std::path::PathBuf::from(&hub.config.database.path);
    let lock = std::path::PathBuf::from(format!("{}.migrate.lock", db.display()));
    {
        let conn = rusqlite::Connection::open(&db).unwrap();
        conn.execute_batch("DROP TABLE hub_sent").unwrap();
    }
    let _ = std::fs::remove_file(&lock);
    let req = request(
        Method::POST,
        "/api/sync/push",
        &[bearer(&hub.token)],
        Vec::new(),
    );
    assert_eq!(
        device_push_gate(&hub.config, req.method(), req.uri().path(), req.headers()).await,
        DevicePush::Device(hub.device_id.clone())
    );
    assert!(!lock.exists(), "no migration lock was taken");
    let conn = rusqlite::Connection::open(&db).unwrap();
    let healed: bool = conn
        .query_row(
            "SELECT EXISTS (SELECT 1 FROM sqlite_master WHERE name = 'hub_sent')",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert!(!healed, "the schema was not initialised");

    // A database file that does not exist is not created by a lookup.
    let mut absent = hub.config.clone();
    let nowhere = hub._dir.path().join("absent.db");
    absent.database.path = nowhere.to_string_lossy().into_owned();
    assert_eq!(
        device_push_gate(&absent, req.method(), req.uri().path(), req.headers()).await,
        DevicePush::Unavailable
    );
    assert!(!nowhere.exists());
}

/// No more than a few lookups run at once. A push that arrives while
/// all of them are taken is answered 503 without the database, whatever
/// its token; one without a token of a device's form is refused as ever,
/// without taking a place.
#[tokio::test(flavor = "multi_thread")]
async fn a_push_beyond_the_lookups_allowed_at_once_is_answered_503() {
    let hub = hub();
    let none_free = std::sync::Arc::new(tokio::sync::Semaphore::new(0));
    let gate = async |headers: Headers<'_>| {
        let req = request(Method::POST, "/api/sync/push", headers, Vec::new());
        device_push_gate_with(
            &none_free,
            &hub.config,
            req.method(),
            req.uri().path(),
            req.headers(),
        )
        .await
    };
    for token in [&hub.token, &hub.revoked_token, &unknown_token()] {
        assert_eq!(gate(&[bearer(token)]).await, DevicePush::Overloaded);
    }
    assert_eq!(
        gate(&[bearer("rhd_not-a-token")]).await,
        DevicePush::Refused
    );
    assert_eq!(gate(&[]).await, DevicePush::Refused);

    let method = Method::POST;
    let headers = hyper::HeaderMap::new();
    let incoming = Incoming {
        method: &method,
        path: "/api/sync/push",
        headers: &headers,
        gui_enabled: false,
        request_host_is_loopback: false,
        rein_http_token: Some(OWNER),
    };
    for policy in POLICIES {
        let pre = pre_dispatch_with(policy, &hub.config, &incoming, DevicePush::Overloaded);
        assert!(pre.device_lookup_failed && !pre.device_push_refused);
        assert_eq!(pre.device, None);
    }

    // A place is given back when its lookup is over.
    let one = std::sync::Arc::new(tokio::sync::Semaphore::new(1));
    for _ in 0..3 {
        let req = request(
            Method::POST,
            "/api/sync/push",
            &[bearer(&hub.token)],
            Vec::new(),
        );
        assert_eq!(
            device_push_gate_with(
                &one,
                &hub.config,
                req.method(),
                req.uri().path(),
                req.headers()
            )
            .await,
            DevicePush::Device(hub.device_id.clone())
        );
    }
    assert_eq!(one.available_permits(), 1);
}

/// The lookup does not run on the thread that serves the request: on
/// a runtime with one thread, other work goes on while a lookup waits for
/// a database another connection holds.
#[tokio::test(flavor = "current_thread")]
async fn a_lookup_that_waits_does_not_hold_the_serving_thread() {
    let hub = hub();
    let locker = rusqlite::Connection::open(&hub.config.database.path).unwrap();
    locker
        .execute_batch("PRAGMA locking_mode = EXCLUSIVE; BEGIN EXCLUSIVE;")
        .unwrap();
    let ticks = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let ticker = {
        let ticks = ticks.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_millis(20)).await;
                ticks.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
        })
    };
    let req = request(
        Method::POST,
        "/api/sync/push",
        &[bearer(&hub.token)],
        Vec::new(),
    );
    let answer = device_push_gate(&hub.config, req.method(), req.uri().path(), req.headers()).await;
    ticker.abort();
    assert_eq!(answer, DevicePush::Unavailable, "the database was held");
    assert!(
        ticks.load(std::sync::atomic::Ordering::SeqCst) >= 5,
        "other tasks ran while the lookup waited"
    );
}

/// A request with more items than one may hold is a 400, with nothing
/// received; a device's own request is never that long.
#[tokio::test(flavor = "multi_thread")]
async fn a_request_with_more_items_than_one_may_hold_is_answered_400() {
    let hub = hub();
    let items: Vec<Value> = (0..crate::hub::server::ingest::MAX_REQUEST_ITEMS + 1)
        .map(|n| json!({"op": "withdraw", "origin_id": format!("w{n}"), "rev": n + 1}))
        .collect();
    let (served, _) = serve(
        AuthPolicy::BearerRequired,
        &hub.config,
        false,
        request(
            Method::POST,
            "/api/sync/push",
            &[marker(), bearer(&hub.token)],
            push_body(items),
        ),
    )
    .await;
    assert_eq!(served.status(), StatusCode::BAD_REQUEST, "{served:?}");
    let Served::Rest(_, body, _) = &served else {
        panic!("the REST layer answers: {served:?}");
    };
    let body: Value = serde_json::from_str(body).unwrap();
    assert_eq!(
        body["error"],
        crate::hub::server::ingest::TOO_MANY_ITEMS,
        "the answer says what is wrong with the request"
    );
    assert!(uploads(&hub.config).is_empty());
}
