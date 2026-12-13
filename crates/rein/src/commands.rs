//! CLI command handlers extracted from main.rs.
//!
//! Each `handle_*` function corresponds to a `Commands` variant in main.rs.
//! The `Commands` enum and argument parsing remain in main.rs; only the handler
//! bodies live here.

use rein::config::ReinConfig;
use rein::extract;
use rein::mcp;
use rein::ops;
use rein::search;
use rein::store;
use rein::types;
use rein::types::MemoryStore;

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// Resolve the set of topic groups for cleanup / consolidate / worker-cleanup.
///
/// This deduplicates the pattern that appeared three times in the old main.rs
/// match block.
pub fn resolve_cleanup_scope(
    store: &store::SqliteStore,
    topic: Option<String>,
    topics: &[String],
    pattern: Option<&str>,
    all: bool,
    exact_topics: bool,
) -> anyhow::Result<Vec<ops::TopicGroup>> {
    let merge_variants = !exact_topics;
    let scope_all = all || (topic.is_none() && topics.is_empty() && pattern.is_none());
    let groups = ops::resolve_topic_groups(
        store,
        topic.as_deref(),
        topics,
        pattern,
        scope_all,
        merge_variants,
    )?;
    Ok(groups)
}

// print_consolidation_report removed — rein consolidate migrated to #[op] inventory.
// The formatting logic now lives in ConsolidateOutput::to_cli_text() (ops/handlers/maintenance.rs).

// print_cleanup_report removed — rein cleanup migrated to #[op] inventory.
// The formatting logic now lives in CleanupOutput::to_cli_text() (ops/handlers/maintenance.rs).

// ---------------------------------------------------------------------------
// Command handlers
// ---------------------------------------------------------------------------

pub async fn handle_serve(
    config: ReinConfig,
    compact: bool,
    sse: bool,
    proxy: bool,
    gui: bool,
) -> anyhow::Result<()> {
    let mut config = config;
    if compact {
        config.server.compact = true;
    }
    if gui {
        config.server.gui_enabled = true;
        config.server.sse_enabled = true;
    }
    if proxy {
        // Note: REIN_PROXY_ACTIVE env var is set externally by shell aliases (claudep, codexp),
        // not here. Setting it here would be UB since tokio workers are already running.
        rein::proxy::run_proxy(config).await?;
    } else if sse || gui {
        config.server.sse_enabled = true;
        mcp::server::run_http(config).await?;
    } else {
        mcp::server::run_stdio(config).await?;
    }
    Ok(())
}

pub async fn handle_ingest(
    config: &ReinConfig,
    content: Option<String>,
    file: Option<String>,
    json_file: Option<String>,
    asynchronous: bool,
    agent_label: Option<String>,
    subagent: bool,
) -> anyhow::Result<()> {
    // `rein ingest` is a local process: its own runtime label and checkout
    // are what the server knows about the caller. `--agent-label` is a claim.
    let caller = ops::OpsRuntime::for_cli(std::sync::Arc::new(config.clone())).caller_provenance();
    let report = match (content, file, json_file) {
        (Some(text), None, None) => {
            if asynchronous {
                ops::queue_ingest_session_text(
                    config,
                    &text,
                    agent_label.as_deref(),
                    subagent,
                    &caller,
                )?
            } else {
                ops::ingest_session_text_report(
                    config,
                    &text,
                    agent_label.as_deref(),
                    subagent,
                    &caller,
                )
                .await?
            }
        }
        (None, Some(path), None) => {
            let text = std::fs::read_to_string(path)?;
            if asynchronous {
                ops::queue_ingest_session_text(
                    config,
                    &text,
                    agent_label.as_deref(),
                    subagent,
                    &caller,
                )?
            } else {
                ops::ingest_session_text_report(
                    config,
                    &text,
                    agent_label.as_deref(),
                    subagent,
                    &caller,
                )
                .await?
            }
        }
        (None, None, Some(path)) => {
            let raw = std::fs::read_to_string(path)?;
            let session: types::SessionIngest = serde_json::from_str(&raw)?;
            if asynchronous {
                ops::queue_ingest_session(
                    config,
                    &session,
                    agent_label.as_deref(),
                    subagent,
                    ops::IngestSource::Caller(caller),
                )?
            } else {
                ops::ingest_session_report(
                    config,
                    &session,
                    agent_label.as_deref(),
                    subagent,
                    &caller,
                )
                .await?
            }
        }
        _ => {
            return Err(anyhow::anyhow!(
                "provide exactly one of --content, --file, or --json-file"
            ));
        }
    };
    if config.server.compact {
        println!(
            "ok queued:{} memories:{} concepts:{} links:{} artifact:{} episode:{}",
            report.queued,
            report.memory_count,
            report.concept_count,
            report.link_count,
            report.artifact_id.as_deref().unwrap_or("-"),
            report.episode_id.as_deref().unwrap_or("-"),
        );
    } else {
        println!(
            "Ingested session: queued={} artifact={} episode={} memories={} concepts={} links={}",
            report.queued,
            report.artifact_id.as_deref().unwrap_or("-"),
            report.episode_id.as_deref().unwrap_or("-"),
            report.memory_count,
            report.concept_count,
            report.link_count
        );
    }
    Ok(())
}

// handle_stats / handle_health migrated to #[op] (see ops/handlers/diagnostics.rs).
// main.rs intercepts those subcommands before Cli::parse() and dispatches through
// OpsCliEntry inventory.

// handle_organize removed — rein organize migrated to #[op] inventory.
// handle_dedup_concepts removed — rein dedup-concepts migrated to #[op] inventory.

pub fn handle_export(
    config: &ReinConfig,
    format: String,
    topic: Option<String>,
    output: Option<String>,
) -> anyhow::Result<()> {
    if !matches!(format.as_str(), "json" | "csv" | "md") {
        anyhow::bail!("unknown export format '{format}', use json, csv, or md");
    }
    let store = config.open_store()?;
    let topics = if let Some(ref t) = topic {
        vec![t.clone()]
    } else {
        store.list_topics()?
    };

    let mut all_memories: Vec<types::Memory> = Vec::new();
    for t in &topics {
        all_memories.extend(store.get_by_topic(t)?);
    }
    all_memories = store.collapse_to_canonicals(all_memories, usize::MAX)?;
    all_memories.sort_by_key(|m| std::cmp::Reverse(m.created_at));

    let content = match format.as_str() {
        "json" => serde_json::to_string_pretty(&all_memories)?,
        "csv" => {
            let mut lines = vec![
                "id,topic,summary,content,importance,keywords,strength,created_at".to_string(),
            ];
            for m in &all_memories {
                let kw = m.keywords.join(";");
                let esc = |s: &str| format!("\"{}\"", s.replace('"', "\"\""));
                lines.push(format!(
                    "{},{},{},{},{},{},{:.3},{}",
                    m.id,
                    esc(&m.topic),
                    esc(&m.summary),
                    esc(&m.content),
                    m.importance,
                    esc(&kw),
                    m.strength,
                    m.created_at.to_rfc3339(),
                ));
            }
            lines.join("\n")
        }
        "md" => {
            let mut parts = vec![format!(
                "# rein Memory Export\n\n{} memories, {} topics\n",
                all_memories.len(),
                topics.len()
            )];
            let mut current_topic = String::new();
            all_memories
                .sort_by(|a, b| a.topic.cmp(&b.topic).then(b.created_at.cmp(&a.created_at)));
            for m in &all_memories {
                if m.topic != current_topic {
                    current_topic = m.topic.clone();
                    parts.push(format!("\n## {}\n", current_topic));
                }
                parts.push(format!(
                    "### {} ({})\n{}\n",
                    m.summary, m.importance, m.content
                ));
            }
            parts.join("\n")
        }
        other => anyhow::bail!("unknown export format '{other}', use json, csv, or md"),
    };

    if let Some(ref path) = output {
        std::fs::write(path, &content)?;
        println!("Exported {} memories to {}", all_memories.len(), path);
    } else {
        println!("{content}");
    }
    Ok(())
}

pub async fn handle_upgrade(
    config: &ReinConfig,
    topic: Option<String>,
    dry_run: bool,
) -> anyhow::Result<()> {
    if extract::llm::create_extractor(config).is_none() {
        eprintln!("rein: WARNING \u{2014} no LLM configured. Upgrade will use local rules only.");
    }
    let store = config.open_store()?;
    let report = ops::run_upgrade(&store, config, topic.as_deref(), dry_run).await?;
    for line in &report.preview_lines {
        println!("{line}");
    }
    if dry_run {
        println!(
            "\nDry run: would enrich {} memories, create {} concepts, {} links across {} topics",
            report.enriched, report.concepts, report.links, report.topics_processed
        );
    } else {
        if report.deprecated > 0 {
            println!("Deprecated {} low-quality memories", report.deprecated);
        }
        println!(
            "Upgrade complete: {} memories enriched, {} memoirs created, {} concepts, {} links",
            report.enriched, report.memoirs, report.concepts, report.links
        );
    }
    Ok(())
}

pub async fn handle_warmup(
    config: &ReinConfig,
    options: search::warmup::WarmupOptions,
) -> anyhow::Result<()> {
    let store = config.open_store()?;
    let report = search::warmup::warmup_with_options(&store, config, options).await;
    let mut line = format!(
        "Warmup complete: {} memories embedded, {} vector rows restored from cache, {} errors",
        report.embedded, report.backfilled_from_cache, report.errors
    );
    if report.skipped_no_provider > 0 {
        line.push_str(&format!(
            ", {} skipped (no embedding provider configured)",
            report.skipped_no_provider
        ));
    }
    if report.revalidation_skipped > 0 {
        line.push_str(&format!(
            ", {} skipped at publish (changed during migration; next warmup fills them)",
            report.revalidation_skipped
        ));
    }
    if report.unembeddable > 0 {
        line.push_str(&format!(
            ", {} refused by the embedding provider (full-text only until their text or the model changes)",
            report.unembeddable
        ));
    }
    println!("{line}");
    if report.provenance_unknown {
        println!(
            "Existing vector rows have no model provenance. If they were produced by the configured \
             embedding model, re-run `rein warmup --trust-existing-vectors`; if the model changed, run \
             `rein warmup --reembed-all` or `rein migrate --reindex`."
        );
    }
    Ok(())
}

// handle_consolidate removed — rein consolidate migrated to #[op] inventory.
// See ops/handlers/maintenance.rs for the new implementation.

// handle_dedup removed — rein dedup migrated to #[op] inventory.
// See ops/handlers/maintenance.rs for the new implementation.

// handle_cleanup removed — rein cleanup migrated to #[op] inventory.
// The handler now lives in OpsRuntime::cleanup() (ops/handlers/maintenance.rs).

pub fn handle_init(opts: rein::init::InitOptions, proxy: bool) -> anyhow::Result<()> {
    if proxy && opts.json {
        anyhow::bail!("--json cannot be combined with --proxy (the proxy step prints text)");
    }
    if opts.json && !opts.list && !opts.dry_run {
        anyhow::bail!("--json needs --list or --dry-run (a run that writes prints text)");
    }
    let outcome = match rein::init::run_init(&opts) {
        Ok(outcome) => outcome,
        Err(e) => {
            if proxy && !opts.list {
                println!("Proxy setup skipped because init failed; fix the error and re-run with --proxy.");
            }
            return Err(e);
        }
    };
    if proxy && !opts.list {
        match outcome {
            rein::init::InitOutcome::PlanOnly => {
                println!("Proxy setup skipped as well; re-run with --yes or --only to apply it.");
            }
            rein::init::InitOutcome::Aborted => println!("Proxy setup skipped as well."),
            _ => {
                rein::init::proxy_configure(opts.dry_run, rein::init::proxy_may_touch_codex(&opts))?
            }
        }
    }
    Ok(())
}

pub async fn handle_worker_memory(config: &ReinConfig) -> anyhow::Result<()> {
    let processed = extract::hooks::queue::drain_memory_queue(config).await?;
    if processed > 0 {
        eprintln!("rein worker: processed {processed} memory jobs");
    }
    Ok(())
}

pub async fn handle_worker_dedup_queue(config: &ReinConfig) -> anyhow::Result<()> {
    let processed = extract::hooks::queue::drain_dedup_queue(config).await?;
    if processed > 0 {
        eprintln!("rein worker: processed {processed} dedup jobs");
    }
    Ok(())
}

pub async fn handle_worker_cleanup_queue(config: &ReinConfig) -> anyhow::Result<()> {
    let processed = extract::hooks::queue::drain_cleanup_queue(config).await?;
    if processed > 0 {
        eprintln!("rein worker: processed {processed} cleanup jobs");
    }
    Ok(())
}

pub async fn handle_worker_merge_refinement_queue(config: &ReinConfig) -> anyhow::Result<()> {
    let processed = extract::hooks::queue::drain_merge_refinement_queue(config).await?;
    if processed > 0 {
        eprintln!("rein worker: processed {processed} merge-refinement jobs");
    }
    Ok(())
}

pub async fn handle_worker_cleanup(
    config: &ReinConfig,
    topic: Option<String>,
    topics: Option<Vec<String>>,
    pattern: Option<String>,
    all: bool,
    exact_topics: bool,
    dry_run: bool,
) -> anyhow::Result<()> {
    let selected_topics = topics.unwrap_or_default();
    let merge_variants = !exact_topics;
    let store = config.open_store()?;
    let groups = resolve_cleanup_scope(
        &store,
        topic,
        &selected_topics,
        pattern.as_deref(),
        all,
        exact_topics,
    )?;
    if groups.is_empty() {
        eprintln!("rein worker: no topics matched the selected scope");
    } else {
        let report =
            ops::run_cleanup_async(&store, config, &groups, merge_variants, dry_run).await?;
        eprintln!(
            "rein worker: cleanup finished; groups={}, memories={}, dedup_removed={}/{}",
            report.consolidation.groups_processed,
            report.consolidation.memories_replaced,
            report.duplicates_merged,
            report.duplicates_found
        );
        if report.consolidation.groups_skipped_llm_error > 0 {
            eprintln!(
                "rein worker: {} groups skipped because the LLM call failed; their memories were left untouched and a later run retries them",
                report.consolidation.groups_skipped_llm_error
            );
        }
    }
    Ok(())
}

pub async fn handle_hook(config: &ReinConfig, action: &str) -> anyhow::Result<()> {
    match action {
        "session-start" => extract::hooks::hook_session_start(config).await?,
        "pre" => extract::hooks::hook_pre_tool_use(config).await?,
        "permission" => extract::hooks::hook_permission_request(config).await?,
        "post" => extract::hooks::hook_post(config).await?,
        "compact" => extract::hooks::hook_compact(config).await?,
        "prompt" => extract::hooks::hook_prompt(config).await?,
        "stop" => extract::hooks::hook_stop(config).await?,
        _ => unreachable!(),
    }
    Ok(())
}

pub fn handle_dashboard(config: &ReinConfig) {
    rein::service::print_dashboard(config);
}

pub fn handle_gui_on() -> anyhow::Result<()> {
    rein::service::start_service("gui", &["serve", "--gui"])?;
    Ok(())
}

pub fn handle_gui_off() -> anyhow::Result<()> {
    rein::service::stop_service("gui")?;
    Ok(())
}

pub fn handle_proxy_on() -> anyhow::Result<()> {
    rein::service::start_service("proxy", &["serve", "--proxy"])?;
    Ok(())
}

pub fn handle_proxy_off() -> anyhow::Result<()> {
    rein::service::stop_service("proxy")?;
    Ok(())
}

// The `rein hub` handlers only print: what they do, and every line of
// text, is in `rein::hub::admin`, where it is tested. A local failure of
// any of them is returned as a fixed sentence with the kind of the error
// (`render_failure`, for a push `render_push_failure`), not the error's own
// text, which can quote the database path.

pub fn handle_hub_enable(
    store: &store::SqliteStore,
    config: &ReinConfig,
    opts: rein::hub::admin::EnableOptions,
) -> anyhow::Result<()> {
    let outcome = match rein::hub::admin::enable(store, config, &opts) {
        Ok(outcome) => outcome,
        Err(error) => anyhow::bail!(rein::hub::admin::render_failure("enable", &error)),
    };
    print!("{}", outcome.render());
    Ok(())
}

pub fn handle_hub_disable(store: &store::SqliteStore) -> anyhow::Result<()> {
    if let Err(error) = rein::hub::admin::disable(store) {
        anyhow::bail!(rein::hub::admin::render_failure("disable", &error));
    }
    print!("{}", rein::hub::admin::DISABLED_TEXT);
    Ok(())
}

pub fn handle_hub_status(
    store: &store::SqliteStore,
    config: &ReinConfig,
    json: bool,
) -> anyhow::Result<()> {
    let status = match rein::hub::admin::status(store, config) {
        Ok(status) => status,
        Err(error) => anyhow::bail!(rein::hub::admin::render_failure("status", &error)),
    };
    if json {
        println!("{}", serde_json::to_string_pretty(&status)?);
    } else {
        print!("{}", status.render());
    }
    Ok(())
}

// The `rein hub server` handlers: what they do and every line of text is
// in `rein::hub::server`. A refusal is printed as it is, any other failure
// as a fixed sentence with the kind of the error (`server::render_failure`).

pub fn handle_hub_server_enable(
    store: &store::SqliteStore,
    config: &ReinConfig,
) -> anyhow::Result<()> {
    let outcome = match rein::hub::server::enable(store, config) {
        Ok(outcome) => outcome,
        Err(error) => anyhow::bail!(rein::hub::server::render_failure("server enable", &error)),
    };
    print!("{}", outcome.render());
    Ok(())
}

pub fn handle_hub_server_disable(store: &store::SqliteStore, purge: bool) -> anyhow::Result<()> {
    let outcome = match rein::hub::server::disable(store, purge) {
        Ok(outcome) => outcome,
        Err(error) => anyhow::bail!(rein::hub::server::render_failure("server disable", &error)),
    };
    print!("{}", outcome.render());
    if purge {
        print!("{}", rein::hub::server::operate::render_left_after(store));
    }
    Ok(())
}

pub fn handle_hub_server_status(store: &store::SqliteStore, json: bool) -> anyhow::Result<()> {
    let status = match rein::hub::server::status(store) {
        Ok(status) => status,
        Err(error) => anyhow::bail!(rein::hub::server::render_failure("server status", &error)),
    };
    if json {
        println!("{}", serde_json::to_string_pretty(&status)?);
    } else {
        print!("{}", status.render());
    }
    Ok(())
}

// The `rein hub device` handlers: what they do and every line of text is
// in `rein::hub::server::devices`. `add` is the one place a device token is
// printed; it is not stored and cannot be printed again.

pub fn handle_hub_device_add(store: &store::SqliteStore, name: &str) -> anyhow::Result<()> {
    use rein::hub::server::devices;
    let added = match devices::add(store, name) {
        Ok(added) => added,
        Err(error) => anyhow::bail!(devices::render_failure("device add", &error)),
    };
    print!("{}", devices::render_added(&added));
    Ok(())
}

pub fn handle_hub_device_list(store: &store::SqliteStore, json: bool) -> anyhow::Result<()> {
    use rein::hub::server::devices;
    let listed = match devices::list(store) {
        Ok(listed) => listed,
        Err(error) => anyhow::bail!(devices::render_failure("device list", &error)),
    };
    if json {
        println!("{}", serde_json::to_string_pretty(&listed)?);
    } else {
        print!("{}", devices::render_list(&listed));
    }
    Ok(())
}

pub fn handle_hub_device_revoke(store: &store::SqliteStore, name: &str) -> anyhow::Result<()> {
    use rein::hub::server::devices;
    let outcome = match devices::revoke(store, name) {
        Ok(outcome) => outcome,
        Err(error) => anyhow::bail!(devices::render_failure("device revoke", &error)),
    };
    print!("{}", devices::render_revoked(outcome));
    Ok(())
}

/// Prints the report, with the ids only for `--json`. A hub that is not
/// what its upload records derive to is returned as an error after the
/// report, which makes the process exit with 1.
pub fn handle_hub_server_verify(store: &store::SqliteStore, json: bool) -> anyhow::Result<()> {
    let report = match rein::hub::server::verify(store) {
        Ok(report) => report,
        Err(error) => anyhow::bail!(rein::hub::server::render_failure("server verify", &error)),
    };
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", report.render());
    }
    if !report.is_clean() {
        anyhow::bail!(rein::hub::server::VERIFY_NOT_CLEAN);
    }
    Ok(())
}

pub fn handle_hub_origin(
    store: &store::SqliteStore,
    memory_id: &str,
    json: bool,
) -> anyhow::Result<()> {
    use rein::hub::server::origin;
    let report = match origin::origin(store, memory_id) {
        Ok(report) => report,
        Err(error) => anyhow::bail!(origin::render_failure(&error)),
    };
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", report.render());
    }
    Ok(())
}

// `rein hub device purge` and `rein hub upload forget`: what they do and
// every line of text is in `rein::hub::server::operate`.

pub fn handle_hub_device_purge(
    store: &store::SqliteStore,
    config: &ReinConfig,
    name: &str,
) -> anyhow::Result<()> {
    use rein::hub::server::operate;
    let outcome = match operate::purge_device(store, config, name) {
        Ok(outcome) => outcome,
        Err(error) => anyhow::bail!(operate::render_failure("device purge", &error)),
    };
    print!("{}", operate::render_purged(outcome));
    print!("{}", operate::render_left_after(store));
    Ok(())
}

pub fn handle_hub_upload_forget(
    store: &store::SqliteStore,
    config: &ReinConfig,
    device: &str,
    origin_id: &str,
) -> anyhow::Result<()> {
    use rein::hub::server::operate;
    let outcome = match operate::forget_upload(store, config, device, origin_id) {
        Ok(outcome) => outcome,
        Err(error) => anyhow::bail!(operate::render_failure("upload forget", &error)),
    };
    print!("{}", operate::render_forgotten(outcome));
    print!("{}", operate::render_left_after(store));
    Ok(())
}

/// Prints the report. A push that did not succeed
/// (`rein::hub::admin::push_succeeded`: any result but `ok`, `busy` or
/// `dry_run`) is returned as an error, which makes the process exit with 1.
/// A push that failed locally is returned as a fixed sentence with the kind
/// of the error (`rein::hub::admin::render_push_failure`), not its text.
pub fn handle_hub_push(
    store: &store::SqliteStore,
    config: &ReinConfig,
    dry_run: bool,
    limit: Option<usize>,
) -> anyhow::Result<()> {
    let report = match rein::hub::admin::push_now(store, config, dry_run, limit) {
        Ok(report) => report,
        // The error's own text can quote the database path.
        Err(error) => anyhow::bail!(rein::hub::admin::render_push_failure(&error)),
    };
    print!("{}", rein::hub::admin::render_push(&report));
    if !rein::hub::admin::push_succeeded(&report) {
        if report.result == "not_accepted" {
            anyhow::bail!("hub push: the hub accepted none of the items it was sent");
        }
        anyhow::bail!("hub push did not complete: {}", report.result);
    }
    Ok(())
}

pub async fn handle_providers_status(
    config: &ReinConfig,
    probe: bool,
    json: bool,
) -> anyhow::Result<()> {
    let report = rein::ops::handlers::providers::status_report(config, probe).await;
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", rein::ops::handlers::providers::render_human(&report));
    }
    Ok(())
}

pub async fn handle_keys_list(config: &ReinConfig, json: bool) -> anyhow::Result<()> {
    let report = rein::ops::handlers::providers::status_report(config, false).await;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "credentials": report.credentials,
                "secrets_file": rein::secrets::default_path(),
            }))?
        );
        return Ok(());
    }
    println!("secrets file: {}", rein::secrets::default_path().display());
    if report.credentials.is_empty() {
        println!("  (no surface needs a key with the current configuration)");
    }
    for c in &report.credentials {
        let name = c.id.split_once(':').map(|(_, n)| n).unwrap_or(&c.id);
        let value = c.masked.clone().unwrap_or_else(|| "missing".into());
        println!(
            "  {name:<24} {value:<16} {:<13} {}",
            c.kind,
            c.used_by.join(", ")
        );
        if let Some(w) = &c.warning {
            println!("    ! {w}");
        }
    }
    Ok(())
}

pub fn handle_keys_set(name: &str, value: Option<String>, stdin: bool) -> anyhow::Result<()> {
    use std::io::{IsTerminal, Read};
    let value = match (value, stdin) {
        (Some(v), _) => v,
        (None, true) => {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s)?;
            s.lines().next().unwrap_or("").to_string()
        }
        (None, false) if std::io::stdin().is_terminal() => {
            rpassword::prompt_password(format!("value for {name} (hidden): "))?
        }
        (None, false) => anyhow::bail!(
            "no value given and stdin is not a terminal: pass --stdin (recommended) or --value"
        ),
    };
    let path = rein::secrets::default_path();
    rein::secrets::set_key(&path, name, &value).map_err(|e| anyhow::anyhow!(e))?;
    let masked = rein::ops::handlers::providers::mask_secret(value.trim());
    println!("stored {name} = {masked} in {}", path.display());
    if std::env::var(name)
        .ok()
        .filter(|v| !v.trim().is_empty())
        .is_some()
    {
        println!("note: {name} is also set in this process environment, which takes precedence");
    }
    // The owner token and the hub token are not provider keys: no surface
    // "uses" them, and the provider hints below would send the operator the
    // wrong way.
    if let Some(lines) = keys_set_note(name) {
        for line in lines {
            println!("{line}");
        }
        return Ok(());
    }
    // Reporting which surfaces use the key needs the config; tolerate a
    // config that does not load (the key is already stored).
    match ReinConfig::load() {
        Ok(config) => {
            let report = rein::ops::handlers::providers::collect(&config, None);
            let used: Vec<String> = report
                .credentials
                .iter()
                .find(|c| c.id == format!("env:{name}"))
                .map(|c| c.used_by.clone())
                .unwrap_or_default();
            if used.is_empty() {
                println!(
                    "no surface currently uses {name} (configure one with `rein providers set …`)"
                );
            } else {
                println!("used by: {}", used.join(", "));
                println!("verify with: rein providers status --probe");
            }
        }
        Err(e) => println!("note: config did not load ({e}); run `rein doctor`"),
    }
    Ok(())
}

/// What `rein keys set` prints for a key that is not a provider key, in
/// place of the surface list and the provider probe hint.
fn keys_set_note(name: &str) -> Option<&'static [&'static str]> {
    match name {
        "REIN_HTTP_TOKEN" => Some(&[
            "used by: HTTP auth (static bearer under `bearer_required`, owner approval under `oauth`)",
            "verify with: rein doctor",
        ]),
        // `rein providers status --probe` never tests this token.
        "REIN_HUB_TOKEN" => Some(&[
            "used by: hub sync (`rein hub push`)",
            "check the setup with: rein hub push --dry-run",
        ]),
        _ => None,
    }
}

pub fn handle_keys_unset(name: &str) -> anyhow::Result<()> {
    let path = rein::secrets::default_path();
    match rein::secrets::unset_key(&path, name).map_err(|e| anyhow::anyhow!(e))? {
        true => println!("removed {name} from {}", path.display()),
        false => println!("{name} was not set in {}", path.display()),
    }
    Ok(())
}

pub async fn handle_keys_probe(
    config: &ReinConfig,
    name: Option<&str>,
    json: bool,
) -> anyhow::Result<()> {
    let mut report = rein::ops::handlers::providers::status_report(config, false).await;
    match name {
        Some(n) => {
            // Filter first so an unknown or unrelated key never triggers
            // network calls against other providers.
            let id = format!("env:{n}");
            if !report.credentials.iter().any(|c| c.id == id) {
                anyhow::bail!("no surface uses {n}");
            }
            rein::ops::handlers::providers::probe_only(&mut report, config, Some(&id)).await;
            report.credentials.retain(|c| c.id == id);
        }
        None => rein::ops::handlers::providers::probe(&mut report, config).await,
    }
    if json {
        println!("{}", serde_json::to_string_pretty(&report.credentials)?);
    } else {
        print!("{}", rein::ops::handlers::providers::render_human(&report));
    }
    Ok(())
}

pub fn handle_providers_set(
    req: rein::config_edit::SetProviderRequest,
    dry_run: bool,
    json: bool,
) -> anyhow::Result<()> {
    let path = rein::config::config_file_path();
    let current = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => anyhow::bail!("{}: {e}", path.display()),
    };
    let outcome =
        rein::config_edit::apply_set_provider(&current, &req).map_err(|e| anyhow::anyhow!(e))?;
    if dry_run {
        if json {
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "path": path,
                    "diff": outcome.diff,
                    "hints": outcome.hints,
                    "toml": outcome.text,
                }))?
            );
        } else {
            println!("would write {}:\n\n{}", path.display(), outcome.text);
            for h in &outcome.hints {
                println!("next: {h}");
            }
        }
        return Ok(());
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    rein::init::atomic_write_string(&path, &outcome.text)?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "path": path,
                "diff": outcome.diff,
                "hints": outcome.hints,
            }))?
        );
    } else {
        println!("updated {}", path.display());
        for d in &outcome.diff {
            println!(
                "  {}: {} → {}",
                d.key,
                d.old.as_deref().unwrap_or("(unset)"),
                d.new
            );
        }
        if outcome.diff.is_empty() {
            println!("  (no changes)");
        }
        for h in &outcome.hints {
            println!("next: {h}");
        }
    }
    Ok(())
}

pub async fn handle_providers_show(
    config: &ReinConfig,
    surface: &str,
    json: bool,
) -> anyhow::Result<()> {
    let name = match surface {
        "embedding" | "extract" | "query_expansion" | "resummerize" | "supermemory" => {
            surface.to_string()
        }
        "async_memory" => "extract.async_memory".into(),
        "intelligent_merge" => "extract.intelligent_merge".into(),
        "reranker" => "search.llm_reranker".into(),
        "judge" => "ars.llm_judge".into(),
        "nightly" => "ars.llm_judge.nightly_cron".into(),
        "synthesis" => "ars.recall_synthesis".into(),
        "concept_summary" => "ars.concept_summary".into(),
        "cold_archive" => "ars.cold_archive".into(),
        other
            if rein::ops::handlers::providers::SURFACES
                .iter()
                .any(|s| s.name == other) =>
        {
            other.to_string()
        }
        other => anyhow::bail!("unknown surface '{other}'"),
    };
    let report = rein::ops::handlers::providers::status_report(config, false).await;
    let Some(s) = report.surfaces.iter().find(|s| s.surface == name) else {
        anyhow::bail!("unknown surface '{surface}'");
    };
    let cred = s
        .credential
        .as_ref()
        .and_then(|id| report.credentials.iter().find(|c| &c.id == id));
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({ "surface": s, "credential": cred }))?
        );
        return Ok(());
    }
    let pm = if s.model.is_empty() {
        s.provider.clone()
    } else {
        format!("{}:{}", s.provider, s.model)
    };
    println!("{:<12} {}", "surface", s.surface);
    println!("{:<12} {}", "role", s.role);
    println!("{:<12} {}", "status", s.status);
    println!("{:<12} {pm}", "provider");
    println!("{:<12} {}", "endpoint", s.endpoint);
    println!("{:<12} {} ({})", "source", s.source_table, s.source_level);
    match cred {
        Some(c) => println!(
            "{:<12} {} = {} ({})",
            "key",
            c.id.trim_start_matches("env:"),
            c.masked.clone().unwrap_or_else(|| "missing".into()),
            c.kind
        ),
        None => println!("{:<12} none needed", "key"),
    }
    Ok(())
}

pub fn handle_providers_vendors(json: bool) -> anyhow::Result<()> {
    let rows: Vec<serde_json::Value> = rein::vendors::VENDOR_PRESETS
        .iter()
        .map(|p| {
            serde_json::json!({
                "name": p.name,
                "chat_endpoint": p.chat_endpoint,
                "embeddings_endpoint": p.embeddings_endpoint,
                "api_key_env": p.api_key_env,
                "auth_header": p.auth_header.config_name(),
                "chat": p.chat,
                "embeddings": p.embeddings,
                "encoding": p.encoding.config_name(),
                "max_batch": p.max_batch,
            })
        })
        .collect();
    if json {
        println!("{}", serde_json::to_string_pretty(&rows)?);
        return Ok(());
    }
    println!("vendor       chat emb  key env                default endpoint");
    for p in rein::vendors::VENDOR_PRESETS {
        println!(
            "{:<12} {:<4} {:<4} {:<22} {}",
            p.name,
            if p.chat { "yes" } else { "-" },
            if p.embeddings { "yes" } else { "-" },
            p.api_key_env.unwrap_or("(none)"),
            p.chat_endpoint
                .or(p.embeddings_endpoint)
                .unwrap_or("(set --endpoint)")
        );
    }
    for p in rein::vendors::VENDOR_PRESETS {
        if let (Some(chat), Some(emb)) = (p.chat_endpoint, p.embeddings_endpoint) {
            if chat != emb {
                println!("note: {} embeddings go to {} (chat: {})", p.name, emb, chat);
            }
        }
    }
    println!("\nuse: rein providers set <surface> --provider <vendor> --model <model>   then   rein keys set <KEY_ENV>");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_with_unknown_format_is_an_error() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let mut config = ReinConfig::default();
        config.database.path = tmp
            .path()
            .join("memories.db")
            .to_string_lossy()
            .into_owned();
        let out = tmp.path().join("out.txt");
        let err = handle_export(
            &config,
            "bogus".into(),
            None,
            Some(out.to_string_lossy().into_owned()),
        )
        .expect_err("unknown format must fail");
        assert!(err.to_string().contains("unknown export format"), "{err}");
        assert!(!out.exists());
    }

    fn hub_options(url: &str) -> rein::hub::admin::EnableOptions {
        rein::hub::admin::EnableOptions {
            hub_url: url.to_string(),
            allow_http: false,
            push_after_gc: true,
            moved: false,
            reset: false,
        }
    }

    /// A store with hub sync enabled for a loopback address nothing
    /// listens on (no test here gets as far as a request), and one hub
    /// table dropped under it.
    fn hub_store_without(table: &str) -> store::SqliteStore {
        let store = store::SqliteStore::in_memory().expect("in-memory store");
        rein::hub::admin::enable(
            &store,
            &ReinConfig::default(),
            &hub_options("http://127.0.0.1:9"),
        )
        .expect("enable");
        store
            .conn()
            .execute_batch(&format!("DROP TABLE {table}"))
            .expect("drop");
        store
    }

    fn assert_kind_only(command: &str, failed: anyhow::Result<()>) {
        let text = format!("{:#}", failed.expect_err("the handler fails"));
        assert!(
            text.starts_with(&format!("hub {command} failed with a local database")),
            "{command}: {text}"
        );
        for raw in ["no such table", "hub_outbox", "hub_state", "database error"] {
            assert!(!text.contains(raw), "{command}: {text}");
        }
    }

    /// The four `rein hub` handlers report a local database failure as a
    /// fixed sentence and a kind: the error's own text can quote the
    /// database path.
    #[test]
    fn the_hub_handlers_report_a_failing_store_without_the_error_text() {
        let config = ReinConfig::default();
        assert_kind_only(
            "enable",
            handle_hub_enable(
                &hub_store_without("hub_outbox"),
                &config,
                hub_options("http://127.0.0.1:9"),
            ),
        );
        assert_kind_only(
            "disable",
            handle_hub_disable(&hub_store_without("hub_state")),
        );
        for json in [false, true] {
            assert_kind_only(
                "status",
                handle_hub_status(&hub_store_without("hub_outbox"), &config, json),
            );
        }
        // The push fails on its first read of the queue, before it builds
        // a client: nothing is sent anywhere.
        for dry_run in [false, true] {
            assert_kind_only(
                "push",
                handle_hub_push(&hub_store_without("hub_outbox"), &config, dry_run, None),
            );
        }
    }

    /// What `rein hub enable` refuses with by its own decision is still
    /// shown as it is, and the handlers succeed on a healthy store.
    #[test]
    fn the_hub_enable_handler_keeps_its_own_refusals_readable() {
        let config = ReinConfig::default();
        let store = store::SqliteStore::in_memory().expect("in-memory store");
        let refused = handle_hub_enable(&store, &config, hub_options("ftp://127.0.0.1"))
            .expect_err("not a usable URL");
        assert!(
            format!("{refused:#}").contains("the hub URL is not usable"),
            "{refused:#}"
        );
        handle_hub_enable(&store, &config, hub_options("http://127.0.0.1:9")).expect("enable");
        let refused = handle_hub_enable(&store, &config, hub_options("http://127.0.0.1:10"))
            .expect_err("another address");
        assert!(
            format!("{refused:#}").contains("--moved")
                && format!("{refused:#}").contains("--reset"),
            "{refused:#}"
        );
        handle_hub_status(&store, &config, false).expect("status");
        handle_hub_disable(&store).expect("disable");
    }

    #[test]
    fn keys_set_names_the_right_check_for_keys_that_are_not_provider_keys() {
        let owner = keys_set_note("REIN_HTTP_TOKEN").expect("the owner token has its own note");
        assert_eq!(owner.last(), Some(&"verify with: rein doctor"));

        let hub = keys_set_note("REIN_HUB_TOKEN").expect("the hub token has its own note");
        assert_eq!(
            hub,
            [
                "used by: hub sync (`rein hub push`)",
                "check the setup with: rein hub push --dry-run",
            ]
        );
        assert!(hub.iter().all(|line| !line.contains("providers")));

        // A provider key gets the surface list and the probe hint instead.
        assert_eq!(keys_set_note("GEMINI_API_KEY"), None);
    }
}
