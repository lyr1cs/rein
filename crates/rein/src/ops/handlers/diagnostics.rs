//! Diagnostics-category op handlers (Phase 1: stats, health; Phase 2.1: doctor).

use clap::Args;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use rein_macros::op;

use crate::doctor::{self, DoctorOptions, DoctorReport};
use crate::ops::render::render_value_as_markdown;
use crate::ops::system_health::{
    self, GrayzoneSnapshot, IndexesSnapshot, QueuesSnapshot, SystemStatus,
};
use crate::ops::SurfaceKind;
use crate::ops::{IntoCliText, IntoJson, IntoMarkdown, OpsRuntime};
use crate::types::{HealthReport, MemoryStore, ReinResult, StoreStats};

#[derive(Serialize, Clone, Debug)]
pub struct StatsOutput {
    pub total_memories: usize,
    pub ltm_count: usize,
    pub stm_count: usize,
    pub topic_count: usize,
    pub avg_strength: f64,
    pub memoir_count: usize,
    pub concept_count: usize,
    pub link_count: usize,
    pub hot_count: usize,
    pub warm_count: usize,
    pub cold_count: usize,
}

impl From<StoreStats> for StatsOutput {
    fn from(s: StoreStats) -> Self {
        Self {
            total_memories: s.total_memories,
            ltm_count: s.ltm_count,
            stm_count: s.stm_count,
            topic_count: s.topic_count,
            avg_strength: s.avg_strength,
            memoir_count: s.memoir_count,
            concept_count: s.concept_count,
            link_count: s.link_count,
            hot_count: s.hot_count,
            warm_count: s.warm_count,
            cold_count: s.cold_count,
        }
    }
}

impl IntoJson for StatsOutput {
    fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(self).unwrap_or(serde_json::Value::Null)
    }
}

impl IntoMarkdown for StatsOutput {
    fn to_markdown(&self) -> String {
        format!(
            "**Memory stats**\n\
             - total: {}\n\
             - LTM: {} / STM: {}\n\
             - topics: {}\n\
             - avg strength: {:.3}\n\
             - tiers: hot={} warm={} cold={}\n\
             - memoirs: {} concepts: {} links: {}",
            self.total_memories,
            self.ltm_count,
            self.stm_count,
            self.topic_count,
            self.avg_strength,
            self.hot_count,
            self.warm_count,
            self.cold_count,
            self.memoir_count,
            self.concept_count,
            self.link_count,
        )
    }
}

impl IntoCliText for StatsOutput {
    fn to_cli_text(&self) -> String {
        self.to_markdown()
    }
}

impl OpsRuntime {
    #[op(
        name = "stats",
        category = "memory",
        description = "Show store statistics — counts, layers, tiers",
        cli(name = "stats"),
        mcp(name = "rein_stats"),
        rest(method = "GET", path = "/api/stats")
    )]
    pub fn stats(&self) -> ReinResult<StatsOutput> {
        let stats = self.with_store(|s| s.stats())?;
        Ok(stats.into())
    }
}

/// `GET /api/version` — server version probe.
///
/// v0.27.3 F5/C4: gated behind `auth = "read_token"` so an unauthenticated
/// caller can no longer fingerprint deployments by querying the version.
/// The previous literal match arm in `mcp/rest.rs` returned the version as
/// `AuthPolicy::Public`. The inventory dispatcher now intercepts the route
/// before that match arm and enforces the declared policy.
#[derive(Serialize, Clone, Debug)]
pub struct VersionOutput {
    pub version: String,
}

impl IntoJson for VersionOutput {
    fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(self).unwrap_or(serde_json::Value::Null)
    }
}

impl IntoMarkdown for VersionOutput {
    fn to_markdown(&self) -> String {
        format!("rein {}", self.version)
    }
}

impl IntoCliText for VersionOutput {
    fn to_cli_text(&self) -> String {
        self.to_markdown()
    }
}

/// Unified Trust & Measurement report for ARS rollout operations.
#[derive(Serialize, Clone, Debug)]
#[serde(transparent)]
pub struct TrustMeasurementOutput(pub crate::ops::trust_measurement::TrustMeasurementReport);

impl IntoJson for TrustMeasurementOutput {
    fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(&self.0).unwrap_or(serde_json::Value::Null)
    }
}

impl IntoMarkdown for TrustMeasurementOutput {
    fn to_markdown(&self) -> String {
        render_value_as_markdown(&self.to_json(), 0)
    }
}

impl IntoCliText for TrustMeasurementOutput {
    fn to_cli_text(&self) -> String {
        serde_json::to_string_pretty(&self.to_json()).unwrap_or_else(|e| format!("Error: {e}"))
    }
}

impl OpsRuntime {
    #[op(
        name = "trust_measurement",
        category = "diagnostics",
        description = "Unified Trust & Measurement snapshot for ARS rollout: release gate, eval gates, index consistency, background observability, and LLM active-learning status.",
        cli(name = "trust-measurement"),
        mcp(name = "rein_trust_measurement"),
        rest(method = "GET", path = "/api/trust-measurement")
    )]
    pub fn trust_measurement(&self) -> ReinResult<TrustMeasurementOutput> {
        let config = self.config.clone();
        let report = self.with_store(|s| Ok(crate::ops::trust_measurement::collect(s, &config)))?;
        Ok(TrustMeasurementOutput(report))
    }
}

impl OpsRuntime {
    #[op(
        name = "version",
        category = "diagnostics",
        description = "Return the running rein server version. Read-only; gated behind read_token auth so unauthenticated callers cannot fingerprint deployments.",
        rest(method = "GET", path = "/api/version"),
        auth = "read_token"
    )]
    pub fn version(&self) -> ReinResult<VersionOutput> {
        Ok(VersionOutput {
            version: env!("CARGO_PKG_VERSION").to_string(),
        })
    }
}

#[derive(Args, Deserialize, JsonSchema, Debug, Clone, Default)]
pub struct HealthParams {
    /// Filter reports to a single topic (positional; pre-A1 CLI compat).
    #[serde(default)]
    pub topic: Option<String>,
}

#[derive(Serialize, Clone, Debug)]
pub struct HealthReportItem {
    pub topic: String,
    pub count: usize,
    pub avg_strength: f64,
    pub stale_count: usize,
    pub needs_consolidation: bool,
}

impl From<HealthReport> for HealthReportItem {
    fn from(r: HealthReport) -> Self {
        Self {
            topic: r.topic,
            count: r.count,
            avg_strength: r.avg_strength,
            stale_count: r.stale_count,
            needs_consolidation: r.needs_consolidation,
        }
    }
}

#[derive(Serialize, Clone, Debug)]
pub struct HealthOutput {
    // Serde-named "health" to preserve the pre-A1 `/api/health` response shape
    // that the Neural Wiki GUI reads from.
    #[serde(rename = "health")]
    pub reports: Vec<HealthReportItem>,
    pub indexes: IndexesSnapshot,
    pub queues: QueuesSnapshot,
    pub grayzone: GrayzoneSnapshot,
    pub status: SystemStatus,
}

impl IntoJson for HealthOutput {
    fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(self).unwrap_or(serde_json::Value::Null)
    }
}

impl IntoMarkdown for HealthOutput {
    fn to_markdown(&self) -> String {
        let mut out = String::new();
        if self.reports.is_empty() {
            out.push_str("(no topic reports)\n");
        } else {
            out.push_str("**Topic health**\n");
            for r in &self.reports {
                out.push_str(&format!(
                    "- {}: count={} avg_strength={:.3} stale={} consolidate={}\n",
                    r.topic, r.count, r.avg_strength, r.stale_count, r.needs_consolidation
                ));
            }
        }
        out.push_str(&format!(
            "\n**System**: {}",
            if self.status.ok { "OK" } else { "DEGRADED" }
        ));
        if !self.status.issues.is_empty() {
            out.push_str("\nIssues:");
            for issue in &self.status.issues {
                out.push_str(&format!("\n- {}", issue));
            }
        }
        out.push_str(&format!(
            "\n**Queues**: memory p={} i={} d={} | cleanup p={} i={} d={} | dedup p={} i={} d={} | merge_refine p={} i={} d={}",
            self.queues.memory.pending, self.queues.memory.inflight, self.queues.memory.dead_letters,
            self.queues.cleanup.pending, self.queues.cleanup.inflight, self.queues.cleanup.dead_letters,
            self.queues.dedup.pending, self.queues.dedup.inflight, self.queues.dedup.dead_letters,
            self.queues.merge_refinement.pending, self.queues.merge_refinement.inflight, self.queues.merge_refinement.dead_letters,
        ));
        out.push_str(&format!(
            "\n**Grayzone pending**: {}",
            self.grayzone.pending
        ));
        out
    }
}

impl IntoCliText for HealthOutput {
    fn to_cli_text(&self) -> String {
        self.to_markdown()
    }
}

impl OpsRuntime {
    #[op(
        name = "health",
        category = "health",
        description = "Per-topic memory health + system index/queue lag",
        cli(name = "health"),
        mcp(name = "rein_health"),
        rest(method = "GET", path = "/api/health")
    )]
    pub fn health(&self, params: HealthParams) -> ReinResult<HealthOutput> {
        let topic = params.topic.as_deref();
        let store = self.config.open_store()?;
        let reports = store.health(topic)?;
        let system = system_health::collect(&store, &self.config);

        let reports = reports.into_iter().map(HealthReportItem::from).collect();

        Ok(HealthOutput {
            reports,
            indexes: system.indexes,
            queues: system.queues,
            grayzone: system.grayzone,
            status: system.status,
        })
    }
}

#[derive(Args, Deserialize, JsonSchema, Debug, Clone, Default)]
pub struct DoctorParams {
    /// Emit machine-readable JSON on CLI (REST always returns JSON).
    #[serde(default)]
    #[arg(long)]
    pub json: bool,
    /// Probe the embedding backend with a real network request.
    #[serde(default)]
    #[arg(long)]
    pub network: bool,
    /// Apply safe local fixes (side-index rebuilds, queue repair).
    #[serde(default)]
    #[arg(long)]
    pub fix: bool,
}

/// CLI and REST wrapper around `DoctorReport`. `json_cli` is a render hint set
/// from the `--json` flag; it's skipped from JSON output so the REST body stays
/// a plain `DoctorReport` (identical to the pre-A1 `/api/doctor` shape).
#[derive(Serialize, Clone, Debug)]
#[serde(transparent)]
pub struct DoctorOutput {
    pub report: DoctorReport,
    #[serde(skip)]
    pub json_cli: bool,
}

impl IntoJson for DoctorOutput {
    fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(&self.report).unwrap_or(serde_json::Value::Null)
    }
}

impl IntoMarkdown for DoctorOutput {
    fn to_markdown(&self) -> String {
        doctor::format_human(&self.report)
    }
}

impl IntoCliText for DoctorOutput {
    fn to_cli_text(&self) -> String {
        if self.json_cli {
            serde_json::to_string_pretty(&self.report)
                .unwrap_or_else(|e| format!("Error serializing report: {e}"))
        } else {
            doctor::format_human(&self.report)
        }
    }
}

impl OpsRuntime {
    #[op(
        name = "doctor",
        category = "diagnostics",
        description = "Run system diagnostics: database, indexes, queues, provider readiness. CLI supports --json/--network/--fix; REST GET is read-only (ignores fix); POST /api/doctor applies fixes — see `doctor_fix` op.",
        cli(name = "doctor"),
        rest(method = "GET", path = "/api/doctor")
    )]
    pub async fn doctor(&self, params: DoctorParams) -> ReinResult<DoctorOutput> {
        let report = doctor::run(
            self.config.as_ref(),
            DoctorOptions {
                network: params.network,
                fix: params.fix,
            },
        )
        .await;
        // Preserve the pre-A1 CLI contract: exit 1 on any FAIL check so CI
        // scripts that grep the exit status keep working. MCP/REST surfaces
        // don't surface exit codes; the adapter ignores non-CLI exits.
        if matches!(self.surface(), SurfaceKind::Cli) {
            self.set_exit_code(report.exit_code());
        }
        Ok(DoctorOutput {
            report,
            json_cli: params.json,
        })
    }
}

/// Body params accepted by `POST /api/doctor`. `fix` defaults to `true`
/// because the whole reason to POST (vs GET) is to apply fixes, but
/// callers can explicitly set `fix: false` to run a mutation-authorized
/// read-only probe — that preserves the pre-migration query-string
/// behavior of `?fix=false` (the GUI does not use this knob today, but
/// external admin scripts might rely on it to assert-without-repair).
/// Extra fields in the JSON body are ignored so client evolution doesn't
/// wedge the server.
#[derive(Deserialize, JsonSchema, Debug, Clone)]
pub struct DoctorFixParams {
    /// Probe the embedding backend during the diagnostic.
    #[serde(default)]
    pub network: bool,
    /// Apply repairs (default true for POST). Set false for a dry-run
    /// diagnostic that still requires the mutation marker.
    #[serde(default = "default_doctor_fix_flag")]
    pub fix: bool,
}

fn default_doctor_fix_flag() -> bool {
    true
}

impl Default for DoctorFixParams {
    fn default() -> Self {
        Self {
            network: false,
            fix: true,
        }
    }
}

impl OpsRuntime {
    #[op(
        name = "doctor_fix",
        category = "diagnostics",
        description = "Run the doctor diagnostic with mutation authorization; defaults to applying fixes. Pass `fix: false` for an authed dry run. REST-only POST counterpart to the read-only GET /api/doctor.",
        mutating = true,
        rest(method = "POST", path = "/api/doctor"),
        auth = "mutation_marker"
    )]
    pub async fn doctor_fix(&self, params: DoctorFixParams) -> ReinResult<DoctorOutput> {
        // The H3 auth framework enforces `x-rein-action: 1` on this route
        // (see mcp/rest.rs enforce_auth_policy + AuthPolicy::MutationMarker);
        // the op body runs only after that gate passes.
        let report = doctor::run(
            self.config.as_ref(),
            DoctorOptions {
                network: params.network,
                fix: params.fix,
            },
        )
        .await;
        Ok(DoctorOutput {
            report,
            json_cli: false,
        })
    }
}

/// Summary of non-secret configuration values surfaced via `rein config`.
///
/// Scope is deliberately narrow: paths + provider/model names + numeric
/// knobs that shape behavior. API keys, tokens, and anything else loaded
/// from environment variables stay out. The CLI-only surface reinforces
/// that — if `rein config` is later promoted to REST/MCP, this struct is
/// already safe to serialize.
#[derive(Serialize, Clone, Debug)]
pub struct ConfigSnapshot {
    pub database_path: String,
    pub embedding_provider: String,
    pub embedding_dimensions: usize,
    /// `<provider>:<model>` identity used for the vector provenance stamp.
    pub embedding_model: String,
    /// Masked key line for the embedding surface, e.g. `GEMINI_API_KEY (AIza••••3f2a, env)`.
    pub embedding_key: String,
    /// Masked key line for the extract surface.
    pub extract_key: String,
    pub extract_provider: String,
    pub extract_model: String,
    pub compact_mode: bool,
    pub sse_enabled: bool,
    pub decay_base_lambda: f64,
    pub dedup_similarity: f64,
}

impl IntoJson for ConfigSnapshot {
    fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(self).unwrap_or(serde_json::Value::Null)
    }
}

impl IntoMarkdown for ConfigSnapshot {
    fn to_markdown(&self) -> String {
        format!(
            "**Configuration**\n\
             - Database path: {}\n\
             - Embedding provider: {}\n\
             - Embedding dimensions: {}\n\
             - Embedding model: {}\n\
             - Embedding key: {}\n\
             - Extract key: {}\n\
             - Extract provider: {}\n\
             - Extract model: {}\n\
             - Compact mode: {}\n\
             - SSE enabled: {}\n\
             - Decay base_lambda: {}\n\
             - Dedup similarity: {}",
            self.database_path,
            self.embedding_provider,
            self.embedding_dimensions,
            self.embedding_model,
            self.embedding_key,
            self.extract_key,
            self.extract_provider,
            self.extract_model,
            self.compact_mode,
            self.sse_enabled,
            self.decay_base_lambda,
            self.dedup_similarity,
        )
    }
}

impl IntoCliText for ConfigSnapshot {
    fn to_cli_text(&self) -> String {
        // Mirror the pre-A1 `rein config` line-by-line output for terminal
        // users that may grep it in scripts.
        format!(
            "Database path: {}\n\
             Embedding provider: {}\n\
             Embedding dimensions: {}\n\
             Embedding model: {}\n\
             Embedding key: {}\n\
             Extract key: {}\n\
             Extract provider: {}\n\
             Extract model: {}\n\
             Compact mode: {}\n\
             SSE enabled: {}\n\
             Decay base_lambda: {}\n\
             Dedup similarity: {}",
            self.database_path,
            self.embedding_provider,
            self.embedding_dimensions,
            self.embedding_model,
            self.embedding_key,
            self.extract_key,
            self.extract_provider,
            self.extract_model,
            self.compact_mode,
            self.sse_enabled,
            self.decay_base_lambda,
            self.dedup_similarity,
        )
    }
}

impl OpsRuntime {
    #[op(
        name = "config",
        category = "diagnostics",
        description = "Show non-secret configuration: database path, providers, models, and tunable knobs. CLI-only to avoid accidental exposure over the network.",
        cli(name = "config")
    )]
    pub fn config_snapshot(&self) -> ReinResult<ConfigSnapshot> {
        let cfg = self.config.as_ref();
        let extract_model = match cfg.extract_provider() {
            crate::config::Provider::Omlx => cfg.extract.omlx.model.clone(),
            crate::config::Provider::None => "none".to_string(),
            _ => cfg.extract.google.model.clone(),
        };
        let report = crate::ops::handlers::providers::collect(cfg, None);
        let key_line = |surface: &str| -> String {
            let Some(s) = report.surfaces.iter().find(|s| s.surface == surface) else {
                return "—".into();
            };
            let Some(id) = &s.credential else {
                return "none needed".into();
            };
            let Some(c) = report.credentials.iter().find(|c| &c.id == id) else {
                return id.clone();
            };
            let name = id.split_once(':').map(|(_, n)| n).unwrap_or(id);
            match &c.masked {
                Some(m) => format!("{name} ({m}, {})", c.kind),
                None => format!("{name} (missing)"),
            }
        };
        Ok(ConfigSnapshot {
            database_path: cfg.resolve_db_path().display().to_string(),
            embedding_provider: cfg.embedding.provider.clone(),
            embedding_dimensions: cfg.embedding.dimensions,
            embedding_model: cfg.embedding_model(),
            embedding_key: key_line("embedding"),
            extract_key: key_line("extract"),
            extract_provider: cfg.extract.provider.clone(),
            extract_model,
            compact_mode: cfg.server.compact,
            sse_enabled: cfg.server.sse_enabled,
            decay_base_lambda: cfg.decay.base_lambda,
            dedup_similarity: cfg.search.dedup_similarity,
        })
    }
}

#[cfg(test)]
mod config_snapshot_tests {
    use super::*;

    #[test]
    fn config_snapshot_shows_masked_keys_only() {
        std::env::remove_var("GEMINI_API_KEY");
        let mut cfg = crate::config::ReinConfig::default();
        cfg.database.path = ":memory:".into();
        cfg.secrets.insert(
            "GEMINI_API_KEY".into(),
            "AIzaSyTESTKEY00000000003f2a".into(),
        );
        let rt = OpsRuntime::for_cli(std::sync::Arc::new(cfg));
        let snap = rt.config_snapshot().unwrap();
        assert_eq!(snap.embedding_model, "google:gemini-embedding-001");
        assert_eq!(
            snap.embedding_key,
            "GEMINI_API_KEY (AIza••••3f2a, secrets_file)"
        );
        assert_eq!(
            snap.extract_key,
            "GEMINI_API_KEY (AIza••••3f2a, secrets_file)"
        );
        let text = snap.to_cli_text();
        assert!(text.contains("Embedding key: GEMINI_API_KEY (AIza••••3f2a"));
        assert!(!text.contains("AIzaSyTESTKEY"));
    }

    #[test]
    fn config_snapshot_extract_model_is_none_when_extract_disabled() {
        let mut cfg = crate::config::ReinConfig::default();
        cfg.database.path = ":memory:".into();
        cfg.extract.provider = "none".into();
        let rt = OpsRuntime::for_cli(std::sync::Arc::new(cfg));
        let snap = rt.config_snapshot().unwrap();
        assert_eq!(snap.extract_model, "none");
    }
}

#[cfg(test)]
mod auth_policy_tests {
    use crate::ops::{AuthPolicy, OpsRestEntry};

    /// v0.27.3 F5/C4: `/api/version` must require `read_token` auth.
    /// The route is registered through the `#[op]` inventory; the REST
    /// dispatcher (`mcp/rest.rs::handle_api_request`) enforces the
    /// declared policy before body collection. A regression here would
    /// re-open the unauthenticated version-fingerprint surface that the
    /// pre-v0.27.3 literal match arm exposed.
    #[test]
    fn c4_api_version_requires_auth() {
        crate::ops::inventory::ensure_unique_registrations();
        let entry = inventory::iter::<OpsRestEntry>()
            .find(|e| e.method == hyper::Method::GET && e.path_template == "/api/version")
            .expect("/api/version GET op should be registered via #[op] inventory");
        assert_eq!(
            entry.auth_policy,
            AuthPolicy::ReadToken,
            "/api/version must be guarded by AuthPolicy::ReadToken (was {:?})",
            entry.auth_policy
        );
        assert!(
            !matches!(entry.auth_policy, AuthPolicy::Public),
            "/api/version must not regress to Public"
        );
    }

    /// v0.28.7+ audit L4 — lock the inventory registration AND auth
    /// policy of `/api/trust-measurement` so future renames can't
    /// silently drop the route off the inventory (re-opening the
    /// pre-v0.27.3 literal-match-arm bypass class) or flip the policy
    /// without an explicit decision.
    ///
    /// **Current expected policy: Public** (matches the surrounding
    /// diagnostic GET pattern e.g. `/api/doctor`). The route exposes
    /// release-gate / eval-gate / index-consistency / active-learning
    /// state, which is more sensitive than `/api/version` was before
    /// the v0.27.3 F5/C4 elevation. Promoting to `ReadToken` is a v0.29
    /// hardening candidate; this test exists to make any such promotion
    /// (or accidental demotion) intentional and visible.
    #[test]
    fn ars_audit_l4_trust_measurement_auth_policy_locked() {
        crate::ops::inventory::ensure_unique_registrations();
        let entry = inventory::iter::<OpsRestEntry>()
            .find(|e| e.method == hyper::Method::GET && e.path_template == "/api/trust-measurement")
            .expect(
                "/api/trust-measurement GET op should be registered via #[op] inventory; \
                 if you intentionally renamed/removed the route, update this regression test",
            );
        assert_eq!(
            entry.auth_policy,
            AuthPolicy::Public,
            "/api/trust-measurement auth_policy was {:?}; if you intentionally \
             promoted to ReadToken/MutationMarker (v0.29 hardening), update this \
             regression test to lock the new policy",
            entry.auth_policy
        );
    }

    /// v0.28.7+ audit L4 — same lockdown for `/api/ars-acceleration-gate`,
    /// which exposes canary status / runtime adoption weights / release
    /// gate detail. See `ars_audit_l4_trust_measurement_auth_policy_locked`
    /// rationale; the same v0.29 ReadToken promotion candidacy applies.
    #[test]
    fn ars_audit_l4_ars_acceleration_gate_auth_policy_locked() {
        crate::ops::inventory::ensure_unique_registrations();
        let entry = inventory::iter::<OpsRestEntry>()
            .find(|e| {
                e.method == hyper::Method::GET && e.path_template == "/api/ars-acceleration-gate"
            })
            .expect(
                "/api/ars-acceleration-gate GET op should be registered via #[op] inventory; \
                 if you intentionally renamed/removed the route, update this regression test",
            );
        assert_eq!(
            entry.auth_policy,
            AuthPolicy::Public,
            "/api/ars-acceleration-gate auth_policy was {:?}; if you intentionally \
             promoted to ReadToken/MutationMarker (v0.29 hardening), update this \
             regression test to lock the new policy",
            entry.auth_policy
        );
    }
}
