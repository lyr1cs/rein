use std::sync::Arc;

use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};

use rein::config;
use rein::ops::{OpsCliEntry, OpsRuntime};

mod commands;

#[derive(Parser)]
#[command(
    name = "rein",
    version,
    about = "Multi-source cross-validated memory for AI agents"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Start MCP server (stdio transport)
    Serve {
        /// Enable compact output mode
        #[arg(long)]
        compact: bool,
        /// Enable SSE transport (HTTP)
        #[arg(long)]
        sse: bool,
        /// Start transparent proxy for LLM API recording
        #[arg(long)]
        proxy: bool,
        /// Enable web GUI (implies --sse)
        #[arg(long)]
        gui: bool,
    },
    /// Ingest a full session/transcript through the extraction pipeline
    Ingest {
        #[arg(short, long, conflicts_with = "file")]
        content: Option<String>,
        #[arg(short, long, conflicts_with = "content")]
        file: Option<String>,
        #[arg(long, conflicts_with_all = ["content", "file"])]
        json_file: Option<String>,
        #[arg(long)]
        asynchronous: bool,
        #[arg(long)]
        agent_label: Option<String>,
        #[arg(long)]
        subagent: bool,
    },
    // Stats + Health migrated to #[op] inventory (see ops/handlers/diagnostics.rs).
    // main() intercepts them before clap::Parser so they're invoked via OpsCliEntry.
    // Doctor migrated to #[op] inventory (see ops/handlers/diagnostics.rs).
    // main() intercepts it via OpsCliEntry before the derived Parser path, and
    // the inventory CLI dispatcher honors the op's `set_exit_code(1)` call so
    // `rein doctor` still exits 1 on any FAIL check for CI scripts.
    // Consolidate migrated to #[op] inventory (see ops/handlers/maintenance.rs).
    // main() intercepts "consolidate" via OpsCliEntry before the derived-enum path.
    // MCP: rein_consolidate. REST: POST /api/consolidate. auth = "mutation_marker".
    // Dedup migrated to #[op] inventory (see ops/handlers/maintenance.rs).
    // main() intercepts "dedup" via OpsCliEntry before the derived-enum path.
    // MCP: rein_dedup. REST: POST /api/dedup. auth = "mutation_marker".
    // IntelligentMergeTry migrated to #[op] inventory (see ops/handlers/maintenance.rs).
    // main() intercepts "intelligent-merge-try" via OpsCliEntry before the derived-enum path.
    // CLI-only surface — no MCP, no REST, no auth attribute.
    // Cleanup migrated to #[op] inventory (see ops/handlers/maintenance.rs).
    // main() intercepts "cleanup" via OpsCliEntry before the derived-enum path.
    // MCP: rein_cleanup (derived→inventory, net zero). REST: POST /api/cleanup. auth = "mutation_marker".
    // NOTE: the legacy --asynchronous flag (queue_cleanup_job) is not carried forward;
    // use `rein worker cleanup <args>` for background worker invocation.
    /// Detect installed coding agents and add rein to the ones you choose
    ///
    /// In a terminal it lists what it found and asks which to configure.
    /// Elsewhere (agents, scripts) it only prints the plan unless --yes or
    /// --only is given.
    Init {
        /// Show the plan without writing anything
        #[arg(long)]
        dry_run: bool,
        /// Configure shell aliases for proxy (rein-proxy, claudep, codexp)
        #[arg(long)]
        proxy: bool,
        /// Only list detected clients and their state
        #[arg(long)]
        list: bool,
        /// JSON output for --list / --dry-run
        #[arg(long)]
        json: bool,
        /// Configure exactly these client ids, comma separated (no prompt),
        /// e.g. codex,cursor. Ids: claude-code, claude-desktop, cursor,
        /// windsurf, vscode, gemini, antigravity, grok, codex, opencode
        #[arg(long, value_name = "IDS")]
        only: Option<String>,
        /// Leave these client ids out, comma separated
        #[arg(long, value_name = "IDS")]
        skip: Option<String>,
        /// Configure every detected, not-yet-configured client without asking
        #[arg(long, short = 'y')]
        yes: bool,
        /// Codex: add the MCP server only, do not install hooks
        #[arg(long)]
        no_hooks: bool,
    },
    // Canonicals migrated to #[op] inventory (see ops/handlers/maintenance.rs).
    // main() intercepts "canonicals" via OpsCliEntry before the derived-enum path.
    // Evidence migrated to #[op] inventory (see ops/handlers/maintenance.rs).
    // main() intercepts "evidence" via OpsCliEntry before the derived-enum path.
    // Gc migrated to #[op] inventory (see ops/handlers/maintenance.rs).
    // main() intercepts "gc" via OpsCliEntry before the derived-enum path.
    // DedupLog migrated to #[op] inventory (see ops/handlers/maintenance.rs).
    // main() intercepts "dedup-log" via OpsCliEntry before the derived-enum path.
    // DedupConcepts migrated to #[op] inventory (see ops/handlers/maintenance.rs).
    // main() intercepts "dedup-concepts" via OpsCliEntry before the derived-enum path.
    // Organize migrated to #[op] inventory (see ops/handlers/maintenance.rs).
    // main() intercepts "organize" via OpsCliEntry before the derived-enum path.
    /// Export memories to file
    Export {
        /// Output format: md, json, or csv (default json)
        #[arg(short, long, default_value = "json")]
        format: String,
        /// Only export memories in this topic
        #[arg(short, long)]
        topic: Option<String>,
        /// Output file (default stdout)
        #[arg(short, long)]
        output: Option<String>,
    },
    /// Upgrade old memories into knowledge graph (concepts + links)
    Upgrade {
        /// Only process memories in this topic
        #[arg(short, long)]
        topic: Option<String>,
        /// Preview what would be extracted without storing
        #[arg(long)]
        dry_run: bool,
    },
    /// Make every live memory durable in the vector store (fill missing
    /// vector rows, rebuild HNSW)
    Warmup {
        /// Attest that existing vector rows were produced by the configured
        /// embedding model (first warmup on a database created before
        /// provenance stamping); stamps provenance after a clean pass.
        #[arg(long)]
        trust_existing_vectors: bool,
        /// Re-embed every live memory under the configured model and replace
        /// the vector table atomically.
        #[arg(long)]
        reembed_all: bool,
    },
    // Config migrated to #[op] inventory (see ops/handlers/diagnostics.rs).
    // CLI-only surface — producing a typed ConfigSnapshot keeps the subset
    // of non-secret fields explicit in case the op is later exposed to
    // REST/MCP.
    // AdaptiveStatus migrated to #[op] inventory (see ops/handlers/adaptive.rs).
    // main() intercepts it via OpsCliEntry before the derived Parser path.
    /// Background worker commands
    Worker {
        #[command(subcommand)]
        action: WorkerAction,
    },
    /// Hook commands
    Hook {
        #[command(subcommand)]
        action: HookAction,
    },
    /// Show service status dashboard
    #[command(alias = "status")]
    Dashboard,
    /// Manage API keys in rein's own secrets file (~/.rein/secrets.env)
    Keys {
        #[command(subcommand)]
        action: KeysAction,
    },
    /// Push long-term memories to a rein hub (off until `rein hub enable`)
    Hub {
        #[command(subcommand)]
        action: HubAction,
    },
    /// Provider wiring and API-key status (masked keys); `status` is the default action
    Providers {
        /// Call each provider once to verify its key (same as `providers status --probe`)
        #[arg(long)]
        probe: bool,
        /// Machine-readable JSON (same as `providers status --json`)
        #[arg(long)]
        json: bool,
        #[command(subcommand)]
        action: Option<ProvidersAction>,
    },
    /// Manage GUI server
    Gui {
        #[arg(value_enum)]
        action: ServiceAction,
    },
    /// Manage proxy server
    Proxy {
        #[arg(value_enum)]
        action: ServiceAction,
    },
    /// v0.27.1 E direction Layer 2: run the nightly stricter offline LLM
    /// judge calibration cron. Reads the 24h cron-archive jsonl, joins
    /// against runtime judge verdicts in feedback_events by synthesis_id,
    /// re-judges via the `[ars.llm_judge.nightly_cron]`-resolved LLM, and
    /// emits SynthesisLlmJudgeOfflineCron / ConceptSummaryLlmJudgeOfflineCron
    /// events. The `judge_calibration` M1 consumer absorbs them on the
    /// next adaptive-pipeline pass and recomputes `runtime_vs_offline_kappa`
    /// + bumps `judge_drift_alert` when κ falls below threshold.
    ///
    /// Default-on in v0.28.6, but still skipped when either judge flag is
    /// disabled by config.
    #[command(name = "judge-calibrate-cron")]
    JudgeCalibrateCron {
        /// Print verbose per-entry processing logs. Default false (only the
        /// final summary report is printed).
        #[arg(long)]
        verbose: bool,
    },
}

#[derive(Clone, clap::ValueEnum)]
enum ServiceAction {
    On,
    Off,
}

#[derive(Subcommand)]
enum HookAction {
    /// Add optional project context at Codex SessionStart
    #[command(name = "session-start")]
    SessionStart,
    /// Conservative guardrails before Codex tool execution (PreToolUse)
    Pre,
    /// Conservative guardrails for Codex permission prompts (PermissionRequest)
    Permission,
    /// Extract facts from tool output (PostToolUse)
    Post,
    /// Extract context before compaction (PreCompact)
    Compact,
    /// Add optional memory context at Codex UserPromptSubmit
    Prompt,
    /// Save session summary on conversation end (Stop)
    Stop,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)] // CLI parse tree; built once
enum ProvidersAction {
    /// Show every surface's provider/model, the keys they need, and the vector-index stamp
    Status {
        /// Call each provider once to verify its key
        #[arg(long)]
        probe: bool,
        /// Machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Point a surface at a provider/model (edits config.toml in place, validated first)
    Set {
        /// embedding | extract | async_memory | intelligent_merge | query_expansion | reranker | resummerize | ars | judge | llm
        surface: String,
        /// google | none | inherit | a vendor name (see `rein providers vendors`)
        #[arg(long)]
        provider: String,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        endpoint: Option<String>,
        #[arg(long)]
        api_key_env: Option<String>,
        /// bearer | x-api-key | api-key
        #[arg(long)]
        auth_header: Option<String>,
        #[arg(long)]
        disable_thinking: Option<bool>,
        /// embedding only
        #[arg(long)]
        dimensions: Option<usize>,
        #[arg(long)]
        send_dimensions: Option<bool>,
        /// float | base64_int8
        #[arg(long)]
        encoding: Option<String>,
        #[arg(long)]
        query_input_type: Option<String>,
        #[arg(long)]
        document_input_type: Option<String>,
        #[arg(long)]
        max_batch: Option<usize>,
        /// Print the resulting TOML without writing
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        json: bool,
    },
    /// Resolved provider/model/key for one surface
    Show {
        surface: String,
        #[arg(long)]
        json: bool,
    },
    /// The built-in vendor preset table
    Vendors {
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum HubAction {
    /// Switch hub sync on for this database and mark what has to be uploaded
    Enable {
        /// Base URL of the hub, e.g. https://hub.example
        #[arg(long, value_name = "URL")]
        hub: String,
        /// Accept a plain http:// URL to a host that is not loopback
        #[arg(long)]
        allow_http: bool,
        /// Do not push after `rein gc`; only `rein hub push` sends
        #[arg(long)]
        no_push_after_gc: bool,
        /// The hub enabled before is now reachable at this URL: keep what
        /// this device knows the hub holds and what is waiting to be sent
        #[arg(long, conflicts_with = "reset")]
        moved: bool,
        /// This is a different hub (or its data is gone): forget what this
        /// device believes the hub holds and upload everything again
        #[arg(long)]
        reset: bool,
    },
    /// Switch hub sync off; what the hub holds goes stale until the next enable
    Disable,
    /// Show the switch, the hub host, and what is pending or held
    Status {
        #[arg(long)]
        json: bool,
    },
    /// Send what is pending now (needs REIN_HUB_TOKEN; see `rein keys set`)
    Push {
        /// Count what would be sent; send and change nothing
        #[arg(long)]
        dry_run: bool,
        /// Send at most this many items
        #[arg(long, value_name = "N")]
        limit: Option<usize>,
    },
    /// Make this database a hub that receives what devices push
    Server {
        #[command(subcommand)]
        action: HubServerAction,
    },
    /// On a hub: the devices that may push to it, and their tokens
    Device {
        #[command(subcommand)]
        action: HubDeviceAction,
    },
    /// On a hub: act on one upload of a device
    Upload {
        #[command(subcommand)]
        action: HubUploadAction,
    },
    /// On a hub: which devices, agents and projects uploaded a memory
    Origin {
        /// The memory's id on the hub
        memory_id: String,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum HubUploadAction {
    /// Forget one upload on the hub: its text goes, its id and revision stay
    Forget {
        /// Name of the device that uploaded it
        device: String,
        /// The upload's id (the memory's id on that device; `rein hub origin` shows it)
        origin_id: String,
    },
}

#[derive(Subcommand)]
enum HubDeviceAction {
    /// Add a device and print its token, once
    Add {
        /// 1 to 32 characters out of a-z, 0-9 and `-`; never used twice
        name: String,
    },
    /// List the devices, revoked ones included
    List {
        #[arg(long)]
        json: bool,
    },
    /// Refuse a device's token from the next request on; what it uploaded stays
    Revoke { name: String },
    /// Remove everything a revoked device uploaded
    Purge { name: String },
}

#[derive(Subcommand)]
enum HubServerAction {
    /// Make this (new, empty) database a hub; refused where `rein hub enable` was used
    Enable,
    /// Take the hub role off this database; without --purge refused while it holds devices or uploads
    Disable {
        /// Also remove every device, upload and derived memory (all devices must be revoked)
        #[arg(long)]
        purge: bool,
    },
    /// Show whether this database is a hub and what it holds
    Status {
        #[arg(long)]
        json: bool,
    },
    /// Check every memory against the upload records it is derived from; changes nothing
    Verify {
        /// Also name the groups and memories that differ
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum KeysAction {
    /// List known keys (masked) and which surfaces use them
    List {
        #[arg(long)]
        json: bool,
    },
    /// Store a key; reads --value, --stdin, or a hidden prompt on a TTY
    Set {
        /// Env-var style name, e.g. OPENAI_API_KEY
        name: String,
        /// Pass the value on the command line (visible in shell history; prefer --stdin)
        #[arg(long, conflicts_with = "stdin")]
        value: Option<String>,
        /// Read the value from stdin (first line)
        #[arg(long)]
        stdin: bool,
    },
    /// Remove a key from the secrets file
    Unset { name: String },
    /// Call providers to verify keys (optionally one key)
    Probe {
        name: Option<String>,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum WorkerAction {
    /// Drain the async memory queue for the current project
    Memory,
    /// Drain queued store-time dedup jobs for the current project
    DedupQueue,
    /// Run a detached cleanup pass in the current project
    Cleanup {
        topic: Option<String>,
        #[arg(long, value_delimiter = ',')]
        topics: Option<Vec<String>>,
        #[arg(long)]
        pattern: Option<String>,
        #[arg(long)]
        all: bool,
        #[arg(long)]
        exact_topics: bool,
        #[arg(long)]
        dry_run: bool,
    },
    /// Drain queued cleanup jobs for the current project
    CleanupQueue,
    /// Drain queued post-merge LLM synthesis jobs for the current project
    MergeRefinementQueue,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_env("REIN_LOG")
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .init();

    // A1: build the clap command and augment it with inventory-registered
    // subcommands so `--help` lists them and clap can parse their args. Then
    // dispatch: if an inventory subcommand matched, invoke its fn pointer;
    // otherwise fall through to the derived-enum path.
    let augmented = augment_with_inventory(Cli::command());
    let matches = augmented.get_matches();

    if let Some((sub_name, sub_matches)) = matches.subcommand() {
        if let Some(entry) = inventory::iter::<OpsCliEntry>().find(|e| e.name == sub_name) {
            let config = config::ReinConfig::load()?;
            let runtime = Arc::new(OpsRuntime::for_cli(Arc::new(config)));
            let out = (entry.invoke)(runtime.clone(), sub_matches).await?;
            println!("{out}");
            if let Some(code) = runtime.take_exit_code() {
                std::process::exit(code);
            }
            return Ok(());
        }
    }

    let cli = Cli::from_arg_matches(&matches)
        .map_err(|e| anyhow::anyhow!("cli arg matches → struct: {e}"))?;
    // Config-editing commands must work even when the current config does
    // not load (that is often why someone is editing it), so they run
    // before `ReinConfig::load()`.
    match &cli.command {
        Some(Commands::Keys {
            action: KeysAction::Set { name, value, stdin },
        }) => return commands::handle_keys_set(name, value.clone(), *stdin),
        Some(Commands::Keys {
            action: KeysAction::Unset { name },
        }) => return commands::handle_keys_unset(name),
        Some(Commands::Providers {
            action: Some(ProvidersAction::Vendors { json }),
            ..
        }) => return commands::handle_providers_vendors(*json),
        Some(Commands::Providers {
            action:
                Some(ProvidersAction::Set {
                    surface,
                    provider,
                    model,
                    endpoint,
                    api_key_env,
                    auth_header,
                    disable_thinking,
                    dimensions,
                    send_dimensions,
                    encoding,
                    query_input_type,
                    document_input_type,
                    max_batch,
                    dry_run,
                    json,
                }),
            ..
        }) => {
            let req = rein::config_edit::SetProviderRequest {
                surface: surface.clone(),
                provider: provider.clone(),
                model: model.clone(),
                endpoint: endpoint.clone(),
                api_key_env: api_key_env.clone(),
                auth_header: auth_header.clone(),
                disable_thinking: *disable_thinking,
                dimensions: *dimensions,
                send_dimensions: *send_dimensions,
                encoding: encoding.clone(),
                query_input_type: query_input_type.clone(),
                document_input_type: document_input_type.clone(),
                max_batch: *max_batch,
            };
            return commands::handle_providers_set(req, *dry_run, *json);
        }
        _ => {}
    }
    let config = config::ReinConfig::load()?;

    match cli.command {
        Some(Commands::Serve {
            compact,
            sse,
            proxy,
            gui,
        }) => commands::handle_serve(config, compact, sse, proxy, gui).await?,
        Some(Commands::Ingest {
            content,
            file,
            json_file,
            asynchronous,
            agent_label,
            subagent,
        }) => {
            commands::handle_ingest(
                &config,
                content,
                file,
                json_file,
                asynchronous,
                agent_label,
                subagent,
            )
            .await?
        }
        // Commands::Organize migrated to #[op] inventory — intercepted via OpsCliEntry above.
        Some(Commands::Export {
            format,
            topic,
            output,
        }) => commands::handle_export(&config, format, topic, output)?,
        Some(Commands::Upgrade { topic, dry_run }) => {
            commands::handle_upgrade(&config, topic, dry_run).await?
        }
        Some(Commands::Warmup {
            trust_existing_vectors,
            reembed_all,
        }) => {
            commands::handle_warmup(
                &config,
                rein::search::warmup::WarmupOptions {
                    trust_existing_vectors,
                    reembed_all,
                },
            )
            .await?
        }
        Some(Commands::Worker { action }) => match action {
            WorkerAction::Memory => commands::handle_worker_memory(&config).await?,
            WorkerAction::DedupQueue => commands::handle_worker_dedup_queue(&config).await?,
            WorkerAction::CleanupQueue => commands::handle_worker_cleanup_queue(&config).await?,
            WorkerAction::MergeRefinementQueue => {
                commands::handle_worker_merge_refinement_queue(&config).await?
            }
            WorkerAction::Cleanup {
                topic,
                topics,
                pattern,
                all,
                exact_topics,
                dry_run,
            } => {
                commands::handle_worker_cleanup(
                    &config,
                    topic,
                    topics,
                    pattern,
                    all,
                    exact_topics,
                    dry_run,
                )
                .await?
            }
        },
        None => {
            println!("rein v{}", env!("CARGO_PKG_VERSION"));
            println!("Run 'rein --help' for usage");
        }
        Some(Commands::Hook { action }) => {
            let action_str = match action {
                HookAction::SessionStart => "session-start",
                HookAction::Pre => "pre",
                HookAction::Permission => "permission",
                HookAction::Post => "post",
                HookAction::Compact => "compact",
                HookAction::Prompt => "prompt",
                HookAction::Stop => "stop",
            };
            commands::handle_hook(&config, action_str).await?
        }
        Some(Commands::Init {
            dry_run,
            proxy,
            list,
            json,
            only,
            skip,
            yes,
            no_hooks,
        }) => commands::handle_init(
            rein::init::InitOptions {
                dry_run,
                list,
                json,
                only,
                skip,
                yes,
                no_hooks,
            },
            proxy,
        )?,
        // Commands::Consolidate removed — intercepted above via OpsCliEntry.
        // Commands::Cleanup removed — intercepted above via OpsCliEntry.
        // DedupLog migrated to #[op] inventory (dedup_log op); intercepted above via OpsCliEntry.
        Some(Commands::Dashboard) => commands::handle_dashboard(&config),
        Some(Commands::Providers {
            probe,
            json,
            action,
        }) => match action.unwrap_or(ProvidersAction::Status { probe, json }) {
            ProvidersAction::Status { probe, json } => {
                commands::handle_providers_status(&config, probe, json).await?
            }
            ProvidersAction::Show { surface, json } => {
                commands::handle_providers_show(&config, &surface, json).await?
            }
            // Set / Vendors returned before the config load above.
            ProvidersAction::Set { .. } | ProvidersAction::Vendors { .. } => unreachable!(),
        },
        Some(Commands::Keys { action }) => match action {
            KeysAction::List { json } => commands::handle_keys_list(&config, json).await?,
            KeysAction::Probe { name, json } => {
                commands::handle_keys_probe(&config, name.as_deref(), json).await?
            }
            // Set / Unset returned before the config load above.
            KeysAction::Set { .. } | KeysAction::Unset { .. } => unreachable!(),
        },
        // After the config load: every hub command works on the opened
        // database, and a push needs the token from the secrets.
        Some(Commands::Hub { action }) => {
            let store = config.open_store()?;
            match action {
                HubAction::Enable {
                    hub,
                    allow_http,
                    no_push_after_gc,
                    moved,
                    reset,
                } => commands::handle_hub_enable(
                    &store,
                    &config,
                    rein::hub::admin::EnableOptions {
                        hub_url: hub,
                        allow_http,
                        push_after_gc: !no_push_after_gc,
                        moved,
                        reset,
                    },
                )?,
                HubAction::Disable => commands::handle_hub_disable(&store)?,
                HubAction::Status { json } => commands::handle_hub_status(&store, &config, json)?,
                HubAction::Push { dry_run, limit } => {
                    commands::handle_hub_push(&store, &config, dry_run, limit)?
                }
                HubAction::Server { action } => match action {
                    HubServerAction::Enable => commands::handle_hub_server_enable(&store, &config)?,
                    HubServerAction::Disable { purge } => {
                        commands::handle_hub_server_disable(&store, purge)?
                    }
                    HubServerAction::Status { json } => {
                        commands::handle_hub_server_status(&store, json)?
                    }
                    HubServerAction::Verify { json } => {
                        commands::handle_hub_server_verify(&store, json)?
                    }
                },
                HubAction::Origin { memory_id, json } => {
                    commands::handle_hub_origin(&store, &memory_id, json)?
                }
                HubAction::Device { action } => match action {
                    HubDeviceAction::Add { name } => {
                        commands::handle_hub_device_add(&store, &name)?
                    }
                    HubDeviceAction::List { json } => {
                        commands::handle_hub_device_list(&store, json)?
                    }
                    HubDeviceAction::Revoke { name } => {
                        commands::handle_hub_device_revoke(&store, &name)?
                    }
                    HubDeviceAction::Purge { name } => {
                        commands::handle_hub_device_purge(&store, &config, &name)?
                    }
                },
                HubAction::Upload { action } => match action {
                    HubUploadAction::Forget { device, origin_id } => {
                        commands::handle_hub_upload_forget(&store, &config, &device, &origin_id)?
                    }
                },
            }
        }
        Some(Commands::Gui { action }) => match action {
            ServiceAction::On => commands::handle_gui_on()?,
            ServiceAction::Off => commands::handle_gui_off()?,
        },
        Some(Commands::Proxy { action }) => match action {
            ServiceAction::On => commands::handle_proxy_on()?,
            ServiceAction::Off => commands::handle_proxy_off()?,
        },
        Some(Commands::JudgeCalibrateCron { verbose }) => {
            // v0.27.1 E direction Layer 2 — emit-only cron. Re-judges
            // sampled syntheses with stricter LLM, writes OfflineCron
            // events. The `judge_calibration` consumer absorbs them on
            // the next slow-channel pass and updates κ + drift alert.
            let store = config.open_store()?;
            let report = rein::ops::judge_calibration::run_judge_calibration_cron(&store, &config)?;
            if verbose {
                println!("considered:                  {}", report.considered);
                println!("emitted (OfflineCron events): {}", report.emitted);
                println!(
                    "skipped (no runtime verdict): {}",
                    report.skipped_no_runtime_verdict
                );
                println!("dropped (errors):             {}", report.dropped);
                println!("dropped (cap reservation):    {}", report.dropped_cap);
            } else {
                println!(
                    "judge-calibrate-cron: considered={} emitted={} skipped={} dropped={}",
                    report.considered,
                    report.emitted,
                    report.skipped_no_runtime_verdict,
                    report.dropped,
                );
            }
        }
    }
    Ok(())
}

/// Inject each `#[op]`-registered CLI subcommand into the top-level clap
/// Command so `--help` and argument parsing work uniformly for migrated and
/// legacy ops alike. Aborts with a clear message if two entries share a name —
/// the same check exists at test time via `inventory_registration.rs` but
/// catching it at startup prevents link-order-dependent silent shadowing.
fn augment_with_inventory(mut cmd: clap::Command) -> clap::Command {
    rein::ops::inventory::ensure_unique_registrations();
    let mut seen: std::collections::HashSet<&'static str> = std::collections::HashSet::new();
    for entry in inventory::iter::<OpsCliEntry>() {
        if !seen.insert(entry.name) {
            panic!(
                "duplicate OpsCliEntry name '{}': two #[op]s registered the same CLI subcommand",
                entry.name
            );
        }
        cmd = cmd.subcommand((entry.build_clap)());
    }
    cmd
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cli_parses_hub_subcommands() {
        let parse = |args: &[&str]| match Cli::try_parse_from(args).map(|cli| cli.command) {
            Ok(Some(Commands::Hub { action })) => action,
            Ok(_) => panic!("{args:?} did not parse as a hub command"),
            Err(e) => panic!("{args:?}: {e}"),
        };
        match parse(&["rein", "hub", "enable", "--hub", "https://hub.example"]) {
            HubAction::Enable {
                hub,
                allow_http,
                no_push_after_gc,
                moved,
                reset,
            } => {
                assert_eq!(hub, "https://hub.example");
                assert!(!allow_http && !no_push_after_gc);
                assert!(!moved && !reset);
            }
            _ => panic!("expected enable"),
        }
        match parse(&[
            "rein",
            "hub",
            "enable",
            "--hub",
            "http://10.0.0.2:8080",
            "--allow-http",
            "--no-push-after-gc",
        ]) {
            HubAction::Enable {
                allow_http,
                no_push_after_gc,
                ..
            } => assert!(allow_http && no_push_after_gc),
            _ => panic!("expected enable"),
        }
        let enable_with = |flag: &str| match parse(&[
            "rein",
            "hub",
            "enable",
            "--hub",
            "https://hub.example",
            flag,
        ]) {
            HubAction::Enable { moved, reset, .. } => (moved, reset),
            _ => panic!("expected enable"),
        };
        assert_eq!(enable_with("--moved"), (true, false));
        assert_eq!(enable_with("--reset"), (false, true));
        assert!(Cli::try_parse_from([
            "rein",
            "hub",
            "enable",
            "--hub",
            "https://hub.example",
            "--moved",
            "--reset",
        ])
        .is_err());
        assert!(matches!(
            parse(&["rein", "hub", "disable"]),
            HubAction::Disable
        ));
        assert!(matches!(
            parse(&["rein", "hub", "status"]),
            HubAction::Status { json: false }
        ));
        assert!(matches!(
            parse(&["rein", "hub", "status", "--json"]),
            HubAction::Status { json: true }
        ));
        assert!(matches!(
            parse(&["rein", "hub", "push"]),
            HubAction::Push {
                dry_run: false,
                limit: None
            }
        ));
        assert!(matches!(
            parse(&["rein", "hub", "push", "--dry-run", "--limit", "25"]),
            HubAction::Push {
                dry_run: true,
                limit: Some(25)
            }
        ));
        let server = |args: &[&str]| match parse(args) {
            HubAction::Server { action } => action,
            _ => panic!("{args:?} did not parse as a hub server command"),
        };
        assert!(matches!(
            server(&["rein", "hub", "server", "enable"]),
            HubServerAction::Enable
        ));
        assert!(matches!(
            server(&["rein", "hub", "server", "disable"]),
            HubServerAction::Disable { purge: false }
        ));
        assert!(matches!(
            server(&["rein", "hub", "server", "disable", "--purge"]),
            HubServerAction::Disable { purge: true }
        ));
        assert!(matches!(
            server(&["rein", "hub", "server", "status"]),
            HubServerAction::Status { json: false }
        ));
        assert!(matches!(
            server(&["rein", "hub", "server", "status", "--json"]),
            HubServerAction::Status { json: true }
        ));
        assert!(matches!(
            server(&["rein", "hub", "server", "verify"]),
            HubServerAction::Verify { json: false }
        ));
        assert!(matches!(
            server(&["rein", "hub", "server", "verify", "--json"]),
            HubServerAction::Verify { json: true }
        ));
        assert!(matches!(
            parse(&["rein", "hub", "origin", "01JABC"]),
            HubAction::Origin { memory_id, json: false } if memory_id == "01JABC"
        ));
        assert!(matches!(
            parse(&["rein", "hub", "origin", "01JABC", "--json"]),
            HubAction::Origin { json: true, .. }
        ));
        assert!(Cli::try_parse_from(["rein", "hub", "origin"]).is_err());
        assert!(Cli::try_parse_from(["rein", "hub", "server"]).is_err());
        let device = |args: &[&str]| match parse(args) {
            HubAction::Device { action } => action,
            _ => panic!("{args:?} did not parse as a hub device command"),
        };
        assert!(matches!(
            device(&["rein", "hub", "device", "add", "laptop"]),
            HubDeviceAction::Add { name } if name == "laptop"
        ));
        assert!(matches!(
            device(&["rein", "hub", "device", "list"]),
            HubDeviceAction::List { json: false }
        ));
        assert!(matches!(
            device(&["rein", "hub", "device", "list", "--json"]),
            HubDeviceAction::List { json: true }
        ));
        assert!(matches!(
            device(&["rein", "hub", "device", "revoke", "laptop"]),
            HubDeviceAction::Revoke { name } if name == "laptop"
        ));
        assert!(matches!(
            device(&["rein", "hub", "device", "purge", "laptop"]),
            HubDeviceAction::Purge { name } if name == "laptop"
        ));
        assert!(Cli::try_parse_from(["rein", "hub", "device", "purge"]).is_err());
        assert!(matches!(
            parse(&["rein", "hub", "upload", "forget", "laptop", "01JABC"]),
            HubAction::Upload {
                action: HubUploadAction::Forget { device, origin_id }
            } if device == "laptop" && origin_id == "01JABC"
        ));
        assert!(Cli::try_parse_from(["rein", "hub", "upload"]).is_err());
        assert!(Cli::try_parse_from(["rein", "hub", "upload", "forget", "laptop"]).is_err());
        assert!(Cli::try_parse_from(["rein", "hub", "device"]).is_err());
        assert!(Cli::try_parse_from(["rein", "hub", "device", "add"]).is_err());
        assert!(Cli::try_parse_from(["rein", "hub", "device", "revoke"]).is_err());
        assert!(Cli::try_parse_from(["rein", "hub", "device", "add", "a", "b"]).is_err());
        assert!(Cli::try_parse_from(["rein", "hub", "server", "enable", "--purge"]).is_err());
        // The hub URL is required, and `rein sync` stays what it was.
        assert!(Cli::try_parse_from(["rein", "hub", "enable"]).is_err());
        assert!(Cli::try_parse_from(["rein", "hub"]).is_err());
    }

    #[test]
    fn test_cli_parses_doctor_flags() {
        // doctor migrated to #[op]; parse via the inventory-built clap command
        // so regressions in the macro's CLI arg emission surface here.
        let entry = inventory::iter::<OpsCliEntry>()
            .find(|e| e.name == "doctor")
            .expect("doctor CLI entry registered");
        let matches = (entry.build_clap)()
            .try_get_matches_from(["doctor", "--json", "--network", "--fix"])
            .expect("doctor flags parse");
        assert!(matches.get_flag("json"));
        assert!(matches.get_flag("network"));
        assert!(matches.get_flag("fix"));
    }
}
