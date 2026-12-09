//! What the `rein hub` commands, the gc hook-in and the doctor check do,
//! as plain functions over a store and a config. Printing is left to the
//! callers.
//!
//! Nothing here prints or logs the hub URL or the token: a status names the
//! hub by host only, and the token is only ever reported as set or missing.

use crate::config::ReinConfig;
use crate::hub::push::{self, PushOptions, PushReport, Settings, HUB_TOKEN_SECRET};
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
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnableOutcome {
    /// Host of the hub URL; the only part of it that is shown.
    pub host: String,
    /// Rows in the outbox after the reconciliation marking.
    pub pending: usize,
    pub push_after_gc: bool,
    pub token_missing: bool,
}

/// Switches hub sync on for this database.
///
/// The URL is checked by the client's policy before anything is written.
/// The settings and the reconciliation marking are one transaction, so a
/// failure leaves the database as it was. Safe to repeat.
pub fn enable(
    store: &SqliteStore,
    config: &ReinConfig,
    opts: &EnableOptions,
) -> ReinResult<EnableOutcome> {
    let endpoint = client::endpoint(&opts.hub_url, opts.allow_http).map_err(|_| {
        ReinError::Config(
            "the hub URL is not usable: give an https:// URL without credentials, query or \
             fragment (http:// only for a loopback host, or with --allow-http)"
                .into(),
        )
    })?;
    let host = endpoint.host_str().unwrap_or_default().to_string();
    // An in-memory database has no path; a push does not ask it for one.
    let db_path = if state::is_in_memory(store) {
        None
    } else {
        Some(state::canonical_db_path(store).ok_or_else(|| {
            ReinError::Config(
                "the database path cannot be resolved; hub sync was not enabled".into(),
            )
        })?)
    };
    let flag = |on: bool| if on { "1" } else { "0" };
    let conn = store.conn();
    outbox::in_transaction(conn, || {
        state::set(conn, state::KEY_ENABLED, "1")?;
        state::set(conn, state::KEY_HUB_URL, opts.hub_url.trim())?;
        state::set(conn, state::KEY_ALLOW_HTTP, flag(opts.allow_http))?;
        state::set(conn, state::KEY_PUSH_AFTER_GC, flag(opts.push_after_gc))?;
        if let Some(path) = &db_path {
            state::set(conn, state::KEY_DB_PATH, path)?;
        }
        outbox::mark_for_reconciliation(store)?;
        Ok(())
    })?;
    Ok(EnableOutcome {
        host,
        pending: outbox::pending_count(store)?,
        push_after_gc: opts.push_after_gc,
        token_missing: config.secret(HUB_TOKEN_SECRET).is_none(),
    })
}

impl EnableOutcome {
    /// What `rein hub enable` prints.
    pub fn render(&self) -> String {
        let mut out = format!("Hub sync is enabled for {}.\n", self.host);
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
    let conn = store.conn();
    Ok(HubStatus {
        enabled: state::is_enabled(conn),
        hub_host: parsed_hub_url(store)?
            .and_then(|url| url.host_str().map(str::to_string))
            .filter(|host| !host.is_empty()),
        token_present: config.secret(HUB_TOKEN_SECRET).is_some(),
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
    })
}

impl HubStatus {
    /// What `rein hub status` prints.
    pub fn render(&self) -> String {
        let on_off = |on: bool| if on { "on" } else { "off" };
        let last = match (&self.last_push_at, &self.last_push_result) {
            (Some(at), Some(result)) => format!("{result} at {at}"),
            (None, Some(result)) => result.clone(),
            _ => "never".to_string(),
        };
        format!(
            "hub sync:      {}\n\
             hub:           {}\n\
             token:         {}\n\
             push after gc: {}\n\
             pending:       {}\n\
             held:          {}\n\
             tombstones:    {}\n\
             last push:     {}\n",
            if self.enabled { "enabled" } else { "disabled" },
            self.hub_host.as_deref().unwrap_or("not set"),
            if self.token_present { "set" } else { "missing" },
            on_off(self.push_after_gc),
            self.pending,
            self.held,
            self.tombstones,
            last,
        )
    }
}

/// The status plus what is wrong with an enabled setup. `warnings` is empty
/// while hub sync is disabled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubDiagnosis {
    pub status: HubStatus,
    pub warnings: Vec<String>,
}

pub fn diagnose(store: &SqliteStore, config: &ReinConfig) -> ReinResult<HubDiagnosis> {
    let status = status(store, config)?;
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
    }
    Ok(HubDiagnosis { status, warnings })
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
    push::run_push(
        store,
        config,
        PushOptions {
            dry_run,
            max_items: limit,
        },
    )
}

/// Whether `rein hub push` exits with 0 for this result.
pub fn push_succeeded(result: &str) -> bool {
    matches!(result, "ok" | "busy" | "dry_run")
}

/// What `rein hub push` prints.
pub fn render_push(report: &PushReport) -> String {
    let mut out = format!("hub push: {}\n", report.result);
    let counts = if report.result == "dry_run" {
        format!(
            "  would send: {} upserts, {} withdrawals, {} forgets; deferred {}; outbox {}\n",
            report.upserted, report.withdrawn, report.forgotten, report.deferred, report.remaining
        )
    } else {
        format!(
            "  upserted {}, withdrawn {}, forgotten {}, unchanged {}, rejected {}, deferred {}, \
             remaining {}\n",
            report.upserted,
            report.withdrawn,
            report.forgotten,
            report.unchanged,
            report.rejected,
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
        "unreachable" => "the hub did not answer; what is pending stays pending",
        "protocol" => "the hub's answer was not understood; is it a rein hub of this version?",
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
/// fails: a push that did not complete is logged and left for the next one.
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

    fn with_token() -> ReinConfig {
        let mut config = ReinConfig::default();
        config
            .secrets
            .insert(HUB_TOKEN_SECRET.to_string(), TOKEN.to_string());
        config
    }

    fn opts(url: &str) -> EnableOptions {
        EnableOptions {
            hub_url: url.to_string(),
            allow_http: false,
            push_after_gc: true,
        }
    }

    fn test_settings() -> Settings {
        Settings {
            transport: Transport::for_test(),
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
                hub_url: "http://hub.example".into(),
                allow_http: true,
                push_after_gc: false,
            },
        )
        .unwrap();
        assert_eq!((again.pending, again.token_missing), (2, false));
        assert!(!again.push_after_gc);
        assert_eq!(get(&store, state::KEY_ALLOW_HTTP).as_deref(), Some("1"));
        assert_eq!(get(&store, state::KEY_PUSH_AFTER_GC).as_deref(), Some("0"));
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
             last push:     never\n"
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
             last push:     unreachable at 2026-12-10T08:00:00+00:00\n"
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
    }

    #[test]
    fn no_listing_shows_the_whole_token() {
        let config = with_token();
        let store = SqliteStore::in_memory().unwrap();
        let outcome = enable(&store, &config, &opts("https://hub.example")).unwrap();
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
            render_push(&push_now(&store, &config, true, None).unwrap()),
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
        enable(&store, &with_token(), &opts("http://127.0.0.1:9")).unwrap();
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

    #[test]
    fn only_ok_busy_and_dry_run_count_as_success() {
        for result in ["ok", "busy", "dry_run"] {
            assert!(push_succeeded(result), "{result}");
        }
        for result in [
            "unauthorized",
            "unreachable",
            "protocol",
            "config",
            "lock_error",
            "disabled",
            "wrong_database",
            "error",
        ] {
            assert!(!push_succeeded(result), "{result}");
        }
    }

    #[test]
    fn push_now_reports_and_the_report_reads_as_text() {
        let store = SqliteStore::in_memory().unwrap();
        let off = push_now(&store, &with_token(), false, None).unwrap();
        assert_eq!(off.result, "disabled");
        assert_eq!(
            render_push(&off),
            "hub push: disabled\n  upserted 0, withdrawn 0, forgotten 0, unchanged 0, rejected 0, \
             deferred 0, remaining 0\n  hub sync is off; `rein hub enable --hub <url>` switches \
             it on\n"
        );

        // A dry run sends nothing; the limit is passed on.
        enable(&store, &with_token(), &opts("https://hub.example")).unwrap();
        for n in 0..3 {
            ltm(&store, &format!("memory {n}"));
        }
        let dry = push_now(&store, &with_token(), true, Some(2)).unwrap();
        assert_eq!((dry.result, dry.upserted, dry.remaining), ("dry_run", 2, 3));
        assert_eq!(
            render_push(&dry),
            "hub push: dry_run\n  would send: 2 upserts, 0 withdrawals, 0 forgets; deferred 0; \
             outbox 3\n"
        );
        assert_eq!(outbox::pending_count(&store).unwrap(), 3);

        // No token: ends before any request.
        let refused = push_now(&store, &ReinConfig::default(), false, None).unwrap();
        assert_eq!(refused.result, "unauthorized");
        assert!(render_push(&refused).contains("rein keys set REIN_HUB_TOKEN"));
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
    fn a_push_after_gc_that_does_not_complete_is_one_warn_line_with_the_result_only() {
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
            // A local failure: the outbox table is gone.
            store.conn().execute_batch("DROP TABLE hub_outbox").unwrap();
            let failed = push_after_gc_with(&store, &with_token(), test_settings());
            [refused, failed]
        });
        assert_eq!(results, ["unauthorized", "error"]);
        let log = String::from_utf8(captured.0.lock().unwrap().clone()).unwrap();
        assert!(
            log.contains("hub push after gc did not complete result=\"unauthorized\""),
            "captured: {log}"
        );
        assert!(log.contains("result=\"error\""), "captured: {log}");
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
}
