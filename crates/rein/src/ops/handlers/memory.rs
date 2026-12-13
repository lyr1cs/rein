//! Memory-category op handlers (Phase 2.5).
//!
//! Each op in this module replaces one legacy MCP `#[tool]`, one derived REST
//! branch, and one CLI arm with a single `#[op]` registered in inventory.
//! The store's public API (`SqliteStore::delete`, etc.) is called directly so
//! no REST shim layer is needed.

use rein_macros::op;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::extract::hooks::project;
use crate::ops::{IntoCliText, IntoJson, IntoMarkdown, OpsRuntime};
use crate::types::{MemoryStore, ReinResult};

/// Largest memory content, in bytes, that any write path may create.
/// `rein_store` and `rein_update` reject larger content, and the extraction
/// admission gate (`extract::hooks::persist`) drops larger items, so hooks,
/// the proxy and the async worker cannot store what a direct call could not.
pub const MAX_MEMORY_CONTENT_BYTES: usize = 100_000;

/// Number of results `rein_recall` returns when the caller gives no `limit`.
pub const RECALL_DEFAULT_LIMIT: usize = 10;

/// Who a manual store is recorded for, as the server knows it.
///
/// The agent is the MCP client's name; failing that, and only when this
/// process was started by the caller (`local_process`: CLI or stdio MCP), the
/// label of the process environment. The project is the caller's checkout,
/// under the same condition. Over REST or the HTTP MCP server the process
/// environment and working directory describe the server, not the caller.
/// The origin is `client` when the agent is the MCP client's name and `local`
/// otherwise. Keywords are never consulted.
fn manual_provenance(
    client_label: Option<&str>,
    local_process: bool,
    runtime_label: &str,
    detected_project: Option<String>,
) -> crate::store::provenance::Provenance {
    use crate::store::provenance::ProvenanceOrigin;
    let client = client_label
        .map(str::trim)
        .filter(|label| !label.is_empty());
    // A name the client reported about itself is `client`; everything this
    // process knows from its own environment and checkout is `local`.
    let (agent, origin) = match client {
        Some(label) => (Some(label), ProvenanceOrigin::Client),
        None => (
            local_process.then_some(runtime_label),
            ProvenanceOrigin::Local,
        ),
    };
    crate::store::provenance::Provenance {
        agent: agent.map(str::to_string),
        project: if local_process {
            detected_project
        } else {
            None
        },
        origin,
    }
}

impl OpsRuntime {
    /// Who a manual write through this runtime (store, update or ingest) is
    /// recorded for; see [`manual_provenance`].
    pub fn caller_provenance(&self) -> crate::store::provenance::Provenance {
        match self.runtime_label.as_deref() {
            Some(label) => self.caller_provenance_with(label),
            None => {
                self.caller_provenance_with(&crate::extract::hooks::parsing::runtime_agent_label())
            }
        }
    }

    /// [`Self::caller_provenance`] with the label of the process environment
    /// passed in, so the rule can be tested without setting that
    /// environment.
    fn caller_provenance_with(&self, runtime_label: &str) -> crate::store::provenance::Provenance {
        // The process environment and working directory name the caller
        // only when the caller started this process; an HTTP server's do
        // not (`OpsRuntime::project_from_cwd`).
        let local_process = self.project_from_cwd;
        let detected_project = if local_process {
            std::env::current_dir()
                .ok()
                .and_then(|dir| project::detect_project(&dir))
        } else {
            None
        };
        manual_provenance(
            self.client_label.as_deref(),
            local_process,
            runtime_label,
            detected_project,
        )
    }
}

/// The bad-request error for content over [`MAX_MEMORY_CONTENT_BYTES`].
fn content_too_large() -> crate::types::ReinError {
    crate::types::ReinError::Config("content too large (max 100KB)".to_string())
        .with_kind(crate::types::OpsErrorKind::BadRequest)
}

// ── forget ───────────────────────────────────────────────────────────────────

/// Parameters for the forget op (`DELETE /api/memories/{id}`).
///
/// The `id` field is bound from the `{id}` path segment on the REST surface
/// (spec §4, path wins over query/body). On the MCP surface, clients pass
/// `{"id": "..."}` as a normal JSON parameter. On the CLI surface, `id` is a
/// required positional argument.
#[derive(clap::Args, Deserialize, JsonSchema, Debug, Clone, Default)]
pub struct ForgetParams {
    /// The memory ID to permanently delete.
    #[arg()]
    pub id: String,
}

/// Output shape for the forget op.
#[derive(Serialize, Clone, Debug)]
pub struct ForgetOutput {
    pub id: String,
    pub deleted: bool,
}

impl IntoJson for ForgetOutput {
    fn to_json(&self) -> serde_json::Value {
        json!({ "id": self.id, "deleted": self.deleted })
    }
}

impl IntoMarkdown for ForgetOutput {
    fn to_markdown(&self) -> String {
        // Compact contract: matches the pre-A1 legacy MCP compact branch
        // verbatim (`format!("ok:{id}")`) so MCP callers that parse this
        // string continue to work.
        format!("ok:{}", self.id)
    }
}

impl IntoCliText for ForgetOutput {
    fn to_cli_text(&self) -> String {
        // Verbatim match of the pre-A1 `handle_forget` CLI output so shell
        // scripts that parse this text continue to work.
        format!("Deleted memory: {}", self.id)
    }
}

// ── list_topics ─────────────────────────────────────────────────────────────

#[derive(clap::Args, Deserialize, JsonSchema, Debug, Clone, Default)]
pub struct ListTopicsParams {}

#[derive(Serialize, Clone, Debug)]
pub struct ListTopicsOutput {
    pub topics: Vec<String>,
    #[serde(skip)]
    pub compact: bool,
}

impl IntoJson for ListTopicsOutput {
    fn to_json(&self) -> serde_json::Value {
        json!({ "topics": self.topics })
    }
}

impl IntoMarkdown for ListTopicsOutput {
    fn to_markdown(&self) -> String {
        crate::mcp::compact::format_topics(&self.topics, self.compact)
    }
}

impl IntoCliText for ListTopicsOutput {
    fn to_cli_text(&self) -> String {
        crate::mcp::compact::format_topics(&self.topics, self.compact)
    }
}

// ── recent ──────────────────────────────────────────────────────────────────

#[derive(clap::Args, Deserialize, JsonSchema, Debug, Clone, Default)]
pub struct RecentParams {
    /// Maximum number of recent memories to return (default 20, max 100).
    #[arg(short, long, default_value = "20")]
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Serialize, Clone, Debug)]
pub struct RecentOutput {
    pub memories: Vec<crate::types::Memory>,
    #[serde(skip)]
    pub compact: bool,
}

impl IntoJson for RecentOutput {
    fn to_json(&self) -> serde_json::Value {
        let items: Vec<serde_json::Value> = self
            .memories
            .iter()
            .map(crate::mcp::rest::memory_to_json)
            .collect();
        json!({ "memories": items })
    }
}

fn format_recent_line(m: &crate::types::Memory, compact: bool) -> String {
    if compact {
        format!("[{}] {}", m.topic, m.summary)
    } else {
        let age = chrono::Utc::now().signed_duration_since(m.created_at);
        let age_str = if age.num_days() > 0 {
            format!("{}d ago", age.num_days())
        } else if age.num_hours() > 0 {
            format!("{}h ago", age.num_hours())
        } else {
            format!("{}m ago", age.num_minutes())
        };
        format!(
            "[{}] {} ({}, {}, str:{:.2})\n  id: {}",
            m.topic, m.summary, m.importance, age_str, m.strength, m.id
        )
    }
}

impl IntoMarkdown for RecentOutput {
    fn to_markdown(&self) -> String {
        if self.memories.is_empty() {
            return "No memories found.".to_string();
        }
        self.memories
            .iter()
            .map(|m| format_recent_line(m, self.compact))
            .collect::<Vec<_>>()
            .join("\n")
    }
}

impl IntoCliText for RecentOutput {
    fn to_cli_text(&self) -> String {
        if self.memories.is_empty() {
            return "No memories found.".to_string();
        }
        self.memories
            .iter()
            .map(|m| {
                if self.compact {
                    format!("[{}] {}", m.topic, m.summary)
                } else {
                    let age = chrono::Utc::now().signed_duration_since(m.created_at);
                    let age_str = if age.num_days() > 0 {
                        format!("{}d ago", age.num_days())
                    } else if age.num_hours() > 0 {
                        format!("{}h ago", age.num_hours())
                    } else {
                        format!("{}m ago", age.num_minutes())
                    };
                    format!(
                        "[{}] {} ({}, {})",
                        m.topic, m.summary, m.importance, age_str
                    )
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

// ── recall ──────────────────────────────────────────────────────────────────

#[derive(clap::Args, Deserialize, JsonSchema, Debug, Clone, Default)]
pub struct RecallMemoryParams {
    /// The search query string.
    #[arg()]
    pub query: String,
    /// Optional topic filter.
    #[arg(short, long)]
    #[serde(default)]
    pub topic: Option<String>,
    /// Optional keyword filter.
    #[arg(short, long)]
    #[serde(default)]
    pub keyword: Option<String>,
    /// Maximum number of results to return (default 10, max 200).
    #[arg(short, long)]
    #[serde(default)]
    pub limit: Option<usize>,
    /// Filter memories created after this date (YYYY-MM-DD or RFC3339).
    #[arg(long)]
    #[serde(default)]
    pub from: Option<String>,
    /// Filter memories created before this date.
    #[arg(long)]
    #[serde(default)]
    pub to: Option<String>,
    /// Override query expansion: true=force, false=disable, null=use config default.
    #[arg(long)]
    #[serde(default)]
    pub expand: Option<bool>,
    /// Cap B (v0.25): when true, the LLM synthesizes a concise narrative over the
    /// top results and returns it alongside the normal results list. Opt-in via the
    /// `[ars].recall_synthesis_enabled` config flag — without that flag this param
    /// has no effect (the outcome will report `skipped_disabled`).
    #[arg(long)]
    #[serde(default)]
    pub synthesize: Option<bool>,
}

#[derive(Serialize, Clone, Debug)]
pub struct RecallMemoryOutput {
    pub results: Vec<crate::search::recall::RecallResult>,
    pub route: String,
    pub request_id: String,
    /// Cap B (v0.25): present only when `synthesize=true` was requested.
    /// `None` means caller did not request synthesis (default behavior).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub synthesis: Option<crate::ops::recall_synthesis::RecallSynthesisOutcome>,
    #[serde(skip)]
    pub compact: bool,
}

impl IntoJson for RecallMemoryOutput {
    fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(self).unwrap_or(serde_json::Value::Null)
    }
}

impl IntoMarkdown for RecallMemoryOutput {
    fn to_markdown(&self) -> String {
        let mut text = crate::mcp::compact::format_recall_results_mcp(&self.results, self.compact);
        if text.is_empty() {
            text = if self.compact {
                "none".to_string()
            } else {
                "No memories found.".to_string()
            };
        }
        if !self.compact && !self.results.is_empty() {
            text = format!(
                "[route: {} | request_id: {}] {}",
                self.route, self.request_id, text
            );
        }
        // Cap B: prepend synthesis narrative when present so MCP clients see
        // the answer first, then the supporting memory list. Skip in compact
        // mode (the compact contract is a single short line).
        if !self.compact {
            if let Some(synth) = self.synthesis.as_ref() {
                if let Some(prose) = synth.synthesis.as_deref() {
                    if !prose.is_empty() {
                        text = format!("[synthesis] {prose}\n\n{text}");
                    }
                }
            }
        }
        text
    }
}

impl IntoCliText for RecallMemoryOutput {
    fn to_cli_text(&self) -> String {
        let body = crate::mcp::compact::format_recall_results(&self.results, self.compact);
        // Cap B: prepend the synthesized narrative when present so the CLI
        // user sees the LLM-produced answer first, then the supporting list.
        // Without this prepend, `rein recall --synthesize` would pay the LLM
        // latency/API cost without any visible benefit on the CLI surface
        // (Codex audit Round 1 finding P2-2).
        if !self.compact {
            if let Some(synth) = self.synthesis.as_ref() {
                if let Some(prose) = synth.synthesis.as_deref() {
                    if !prose.is_empty() {
                        return format!("[synthesis]\n{prose}\n\n{body}");
                    }
                }
            }
        }
        body
    }
}

// ── store ───────────────────────────────────────────────────────────────────

fn deserialize_keywords<'de, D>(deserializer: D) -> Result<Option<Vec<String>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize;
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum StringOrVec {
        Vec(Vec<String>),
        String(String),
    }
    match Option::<StringOrVec>::deserialize(deserializer)? {
        None => Ok(None),
        Some(StringOrVec::Vec(v)) => Ok(Some(v)),
        Some(StringOrVec::String(s)) => Ok(Some(
            s.split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect(),
        )),
    }
}

#[derive(clap::Args, Deserialize, JsonSchema, Debug, Clone, Default)]
pub struct StoreMemoryParams {
    /// Topic/category for the memory.
    #[arg(short, long)]
    pub topic: String,
    /// The content to store.
    #[arg(short, long)]
    pub content: String,
    /// Importance level: low, medium, high, or critical (default medium).
    #[arg(short = 'I', long, default_value = "medium")]
    #[serde(default)]
    pub importance: Option<String>,
    /// Keywords (comma-separated on CLI, array or comma-string on MCP).
    #[arg(short, long, value_delimiter = ',')]
    #[serde(default, deserialize_with = "deserialize_keywords")]
    pub keywords: Option<Vec<String>>,
}

#[derive(Serialize, Clone, Debug)]
pub struct StoreMemoryOutput {
    pub id: String,
    #[serde(skip)]
    pub compact: bool,
}

impl IntoJson for StoreMemoryOutput {
    fn to_json(&self) -> serde_json::Value {
        json!({ "id": self.id })
    }
}

impl IntoMarkdown for StoreMemoryOutput {
    fn to_markdown(&self) -> String {
        crate::mcp::compact::format_store_result(&self.id, self.compact)
    }
}

impl IntoCliText for StoreMemoryOutput {
    fn to_cli_text(&self) -> String {
        crate::mcp::compact::format_store_result(&self.id, self.compact)
    }
}

// ── update ──────────────────────────────────────────────────────────────────

#[derive(clap::Args, Deserialize, JsonSchema, Debug, Clone, Default)]
pub struct UpdateParams {
    /// The memory ID to update.
    #[arg()]
    pub id: String,
    /// New content for the memory.
    #[arg(short, long)]
    pub content: String,
    /// New importance level (low, medium, high, critical).
    #[arg(short = 'I', long)]
    #[serde(default)]
    pub importance: Option<String>,
}

#[derive(Serialize, Clone, Debug)]
pub struct UpdateOutput {
    pub id: String,
    pub updated: bool,
}

impl IntoJson for UpdateOutput {
    fn to_json(&self) -> serde_json::Value {
        json!({ "id": self.id, "updated": self.updated })
    }
}

impl IntoMarkdown for UpdateOutput {
    fn to_markdown(&self) -> String {
        format!("ok:{}", self.id)
    }
}

impl IntoCliText for UpdateOutput {
    fn to_cli_text(&self) -> String {
        format!("Updated memory: {}", self.id)
    }
}

// ── timeline ────────────────────────────────────────────────────────────────

#[derive(clap::Args, Deserialize, JsonSchema, Debug, Clone, Default)]
pub struct TimelineParams {
    /// Start date (YYYY-MM-DD or RFC3339).
    #[arg(long)]
    #[serde(default)]
    pub from: Option<String>,
    /// End date (YYYY-MM-DD or RFC3339).
    #[arg(long)]
    #[serde(default)]
    pub to: Option<String>,
    /// Maximum entries (default 20, max 200).
    #[arg(short, long)]
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Serialize, Clone, Debug)]
pub struct TimelineOutput {
    pub events: Vec<(chrono::DateTime<chrono::Utc>, String)>,
}

impl IntoJson for TimelineOutput {
    fn to_json(&self) -> serde_json::Value {
        json!({
            "events": self.events.iter().map(|(dt, desc)| json!({
                "timestamp": dt.to_rfc3339(),
                "description": desc,
            })).collect::<Vec<_>>()
        })
    }
}

impl IntoMarkdown for TimelineOutput {
    fn to_markdown(&self) -> String {
        if self.events.is_empty() {
            return "No events found in the specified range.".to_string();
        }
        self.events
            .iter()
            .map(|(dt, desc)| format!("{} {}", dt.format("%Y-%m-%d %H:%M"), desc))
            .collect::<Vec<_>>()
            .join("\n")
    }
}

impl IntoCliText for TimelineOutput {
    fn to_cli_text(&self) -> String {
        IntoMarkdown::to_markdown(self)
    }
}

// ── concept_history ─────────────────────────────────────────────────────────

#[derive(clap::Args, Deserialize, JsonSchema, Debug, Clone, Default)]
pub struct ConceptHistoryParams {
    /// Memoir containing the concept.
    #[arg(long)]
    pub memoir: String,
    /// Name of the concept.
    #[arg(long)]
    pub name: String,
    /// Maximum revisions to return (default 10, max 100).
    #[arg(short, long)]
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Serialize, Clone, Debug)]
pub struct ConceptHistoryOutput {
    pub current_name: String,
    pub current_revision: u32,
    pub current_confidence: f32,
    pub current_definition: String,
    /// v0.24 ARS: rolling LLM-generated summary of the concept's current state.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub living_summary: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub living_summary_updated_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub living_summary_source_revision: Option<u32>,
    pub history: Vec<ConceptRevisionSummary>,
}

#[derive(Serialize, Clone, Debug)]
pub struct ConceptRevisionSummary {
    pub revision: u32,
    pub created_at: chrono::DateTime<chrono::Utc>,
    pub episode_id: Option<String>,
    pub definition: String,
}

impl IntoJson for ConceptHistoryOutput {
    fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(self).unwrap_or(serde_json::Value::Null)
    }
}

impl IntoMarkdown for ConceptHistoryOutput {
    fn to_markdown(&self) -> String {
        let mut lines = vec![format!(
            "## {} (current: r{}, confidence: {:.2})\n{}\n",
            self.current_name,
            self.current_revision,
            self.current_confidence,
            self.current_definition
        )];
        if let Some(summary) = &self.living_summary {
            lines.push(format!("### Living summary\n{summary}\n"));
        }
        if self.history.is_empty() {
            lines.push("No revision history (concept has not been refined yet).".to_string());
        } else {
            lines.push(format!(
                "### Revision History ({} entries)\n",
                self.history.len()
            ));
            for rev in &self.history {
                let ep = rev.episode_id.as_deref().unwrap_or("none");
                lines.push(format!(
                    "- **r{}** ({}) [episode: {}]\n  {}\n",
                    rev.revision,
                    rev.created_at.format("%Y-%m-%d %H:%M"),
                    ep,
                    rev.definition.chars().take(200).collect::<String>()
                ));
            }
        }
        lines.join("\n")
    }
}

impl IntoCliText for ConceptHistoryOutput {
    fn to_cli_text(&self) -> String {
        IntoMarkdown::to_markdown(self)
    }
}

fn parse_dt_start(s: &str) -> Option<chrono::DateTime<chrono::Utc>> {
    // Surrounding blanks are not part of the date; the callers' blank check
    // trims too, so " 2026-01-01" must parse here rather than be rejected.
    let s = s.trim();
    if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(s) {
        return Some(dt.with_timezone(&chrono::Utc));
    }
    if let Ok(date) = chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d") {
        let dt = date.and_hms_opt(0, 0, 0)?;
        return Some(chrono::DateTime::<chrono::Utc>::from_naive_utc_and_offset(
            dt,
            chrono::Utc,
        ));
    }
    None
}

fn parse_dt_end(s: &str) -> Option<chrono::DateTime<chrono::Utc>> {
    // Surrounding blanks are not part of the date; the callers' blank check
    // trims too, so " 2026-01-01" must parse here rather than be rejected.
    let s = s.trim();
    if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(s) {
        return Some(dt.with_timezone(&chrono::Utc));
    }
    if let Ok(date) = chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d") {
        let dt = date.and_hms_opt(23, 59, 59)?;
        return Some(chrono::DateTime::<chrono::Utc>::from_naive_utc_and_offset(
            dt,
            chrono::Utc,
        ));
    }
    None
}

// ── get_memory ──────────────────────────────────────────────────────────────

#[derive(clap::Args, Deserialize, JsonSchema, Debug, Clone, Default)]
pub struct GetMemoryParams {
    /// The memory ID to fetch.
    #[arg()]
    pub id: String,
}

/// Wraps the rich JSON shape returned by the pre-A1 derived handler:
/// flattened memory fields + a nested `memory` key + `evidence` array.
#[derive(Serialize, Clone, Debug)]
#[serde(transparent)]
pub struct GetMemoryOutput(pub serde_json::Value);

impl IntoJson for GetMemoryOutput {
    fn to_json(&self) -> serde_json::Value {
        self.0.clone()
    }
}

impl IntoMarkdown for GetMemoryOutput {
    fn to_markdown(&self) -> String {
        let id = self.0.get("id").and_then(|v| v.as_str()).unwrap_or("?");
        let summary = self.0.get("summary").and_then(|v| v.as_str()).unwrap_or("");
        format!("memory {id}: {summary}")
    }
}

impl IntoCliText for GetMemoryOutput {
    fn to_cli_text(&self) -> String {
        serde_json::to_string_pretty(&self.0).unwrap_or_default()
    }
}

impl OpsRuntime {
    #[op(
        name = "get_memory",
        category = "memory",
        description = "Fetch a single memory by ID with linked evidence.",
        rest(method = "GET", path = "/api/memories/{id}"),
        auth = "read_token"
    )]
    pub fn get_memory(&self, params: GetMemoryParams) -> ReinResult<GetMemoryOutput> {
        let id = params.id.clone();
        self.with_store(|store| {
            let m = store.get(&id)?;
            let canonical_id = m.canonical_id.clone().unwrap_or_else(|| m.id.clone());
            let mut body = crate::mcp::rest::memory_to_json(&m);
            // `evidence` is preview-capped at 200 rows; `evidence_total` is
            // the un-truncated row count so the UI can label honestly
            // (e.g. "Showing 200 of 543") instead of claiming the preview
            // size IS the total. Cap chosen well above the typical evidence
            // count while still bounded for absurd canonicals.
            const EVIDENCE_PREVIEW_CAP: usize = 200;
            let evidence_total = store.count_memory_evidence(&canonical_id).unwrap_or(0);
            let evidence = store
                .list_memory_evidence(&canonical_id, EVIDENCE_PREVIEW_CAP)
                .unwrap_or_default()
                .into_iter()
                .filter(|item| item.memory_id.as_deref() != Some(canonical_id.as_str()))
                .map(|item| {
                    json!({
                        "id": item.id,
                        "canonical_id": item.canonical_id,
                        "memory_id": item.memory_id,
                        "source_topic": item.source_topic,
                        "summary": item.summary,
                        "content": item.content,
                        "keywords": item.keywords,
                        "source": format!("{}", item.source),
                        "created_at": item.created_at.to_rfc3339(),
                        "imported_at": item.imported_at.to_rfc3339(),
                    })
                })
                .collect::<Vec<_>>();
            if let Some(obj) = body.as_object_mut() {
                obj.insert("memory".to_string(), crate::mcp::rest::memory_to_json(&m));
                obj.insert("evidence".to_string(), json!(evidence));
                obj.insert("evidence_total".to_string(), json!(evidence_total));
            }
            Ok(GetMemoryOutput(body))
        })
    }

    #[op(
        name = "recall",
        category = "memory",
        description = "Search and recall memories by semantic query. 3-channel waterfall: FTS5 (Tantivy BM25) → HNSW vectors → Gemini API, fused via RRF/CC with query expansion, LLM reranking, and Ebbinghaus decay weighting.",
        cli(name = "recall"),
        mcp(name = "rein_recall")
    )]
    pub fn recall(&self, params: RecallMemoryParams) -> ReinResult<RecallMemoryOutput> {
        let limit = params.limit.unwrap_or(RECALL_DEFAULT_LIMIT).min(200);
        let time_from = params.from.as_deref().and_then(parse_dt_start);
        let time_to = params.to.as_deref().and_then(parse_dt_end);
        // A bound that was given but does not parse is a caller error, not
        // "no bound". A blank value still means no bound.
        let given = |v: &Option<String>| v.as_deref().is_some_and(|s| !s.trim().is_empty());
        if given(&params.from) && time_from.is_none() {
            return Err(crate::types::ReinError::Config(format!(
                "invalid 'from' date format: {:?}",
                params.from
            ))
            .with_kind(crate::types::OpsErrorKind::BadRequest));
        }
        if given(&params.to) && time_to.is_none() {
            return Err(crate::types::ReinError::Config(format!(
                "invalid 'to' date format: {:?}",
                params.to
            ))
            .with_kind(crate::types::OpsErrorKind::BadRequest));
        }
        let request_id = ulid::Ulid::new().to_string();
        let query = params.query.clone();
        let topic = params.topic.clone();
        let keyword = params.keyword.clone();
        let expand = params.expand;
        let synthesize = params.synthesize;
        let compact = self.compact();

        let route =
            crate::search::classify::classify(&query, time_from.is_some(), time_to.is_some());
        let route_name = route.query_type.to_string();
        let req_id_clone = request_id.clone();

        // Phase 1: pull results AND a snapshot of the adaptive state out of
        // `with_store`. The adaptive snapshot is what `run_recall_synthesis`
        // needs for the v0.26 D-direction per-query gate (see
        // `decide_synthesize`); loading it inside the store closure keeps
        // every recall call observing a single consistent state across the
        // search and the synthesis decision.
        //
        // Synthesis itself is called OUTSIDE the store closure because it
        // (a) needs no DB access and (b) wraps a `block_in_place` call to
        // drive the LLM that should not be nested inside any store
        // transaction guard.
        let (results, adaptive_state, runtime_adoption) = self.with_store(|store| {
            let results = crate::search::recall::recall_temporal_with_request_id(
                store,
                &self.config,
                &query,
                topic.as_deref(),
                keyword.as_deref(),
                limit,
                time_from,
                time_to,
                expand,
                false,
                Some(req_id_clone.clone()),
            )
            .map_err(|e| crate::types::ReinError::Config(format!("{e}")))?;
            // v0.26 D direction: load the adaptive snapshot once per
            // recall (matches the established pattern in
            // `ops/resummerize.rs:150`, `ops/concept_summary.rs:95`,
            // `ops/dedup.rs:992`). `unwrap_or_default` mirrors fresh-install
            // behavior; the gate's cold-start branches handle the empty
            // case gracefully.
            let adaptive_state =
                crate::store::adaptive::AdaptiveState::restore_snapshot(store.conn())
                    .unwrap_or_default();
            let runtime_adoption = crate::ops::recall_synthesis::RecallSynthesisRuntimeAdoption {
                synthesis_gate:
                    crate::ops::ars_tuning::parameter_policy_runtime_adoption_weight_for(
                        store.conn(),
                        &self.config,
                        &adaptive_state,
                        "synthesis_gate",
                    ),
                judge_sample_rate:
                    crate::ops::ars_tuning::parameter_policy_runtime_adoption_weight_for(
                        store.conn(),
                        &self.config,
                        &adaptive_state,
                        "judge_sample_rate",
                    ),
                llm_feedback_decay:
                    crate::ops::ars_tuning::parameter_policy_runtime_adoption_weight_for(
                        store.conn(),
                        &self.config,
                        &adaptive_state,
                        "llm_feedback_decay",
                    ),
                judge_structural: crate::ops::ars_tuning::resolve_judge_structural_trust(
                    store.conn(),
                    &self.config,
                    crate::store::adaptive::JudgeSurface::Synthesis,
                    chrono::Utc::now().timestamp(),
                ),
            };
            Ok((results, adaptive_state, runtime_adoption))
        })?;

        // Phase 2: optional synthesis (Cap B / v0.26 D direction). Returns
        // `None` when caller did not request synthesis; returns
        // `Some(outcome)` otherwise — the outcome's `skipped_*` flags
        // explain what happened. The fresh `adaptive_state` snapshot drives
        // `decide_synthesize`'s per-cluster gate; passing `None` would
        // force every recall through the global flag and erase the
        // per-cluster signal entirely.
        //
        // v0.26.1: pass the classified `query_type.synthesis_bucket_label()`
        // (capitalised "Semantic"|"Episodic"|...) so the gate reads from
        // the same per-cluster bucket the M1 consumer writes into. v0.26.0
        // hardcoded "Semantic" inside `run_recall_synthesis`, which silently
        // misrouted every non-Semantic query.
        let synthesis = crate::ops::recall_synthesis::run_recall_synthesis_with_policy(
            &results,
            &query,
            &self.config,
            synthesize,
            route.query_type.synthesis_bucket_label(),
            Some(&adaptive_state),
            None,
            runtime_adoption,
        );

        Ok(RecallMemoryOutput {
            results,
            route: route_name,
            request_id,
            synthesis,
            compact,
        })
    }

    #[op(
        name = "store",
        category = "memory",
        description = "Store a new memory with topic, content, importance, and keywords. Automatically deduplicates against existing memories.",
        mutating = true,
        cli(name = "store"),
        mcp(name = "rein_store")
    )]
    pub fn store_memory(&self, params: StoreMemoryParams) -> ReinResult<StoreMemoryOutput> {
        if params.content.len() > MAX_MEMORY_CONTENT_BYTES {
            return Err(content_too_large());
        }
        let importance: crate::types::Importance =
            match params.importance.as_deref().unwrap_or("medium").parse() {
                Ok(imp) => imp,
                Err(_) => {
                    return Err(crate::types::ReinError::Config(format!(
                        "invalid importance {:?}: must be one of low, medium, high, critical",
                        params.importance.as_deref().unwrap_or("")
                    ))
                    .with_kind(crate::types::OpsErrorKind::BadRequest))
                }
            };
        // Caller-supplied keywords are stored as given and never read as
        // provenance; who stored this is decided here.
        let keywords = params.keywords.unwrap_or_default();
        let who = self.caller_provenance();
        let memory = crate::ops::build_memory(
            &self.config,
            params.topic,
            params.content.clone(),
            importance,
            keywords,
            crate::types::Source::Manual,
        );
        let config = self.config.clone();
        let compact = self.compact();
        self.with_store(|store| {
            let id = crate::ops::store_memory(store, &config, memory, &who)?;
            Ok(StoreMemoryOutput { id, compact })
        })
    }

    #[op(
        name = "update",
        category = "memory",
        description = "Update the content of an existing memory by ID. Optionally reassign importance, which adjusts the decay layer.",
        mutating = true,
        cli(name = "update"),
        mcp(name = "rein_update")
    )]
    pub fn update(&self, params: UpdateParams) -> ReinResult<UpdateOutput> {
        let base_lambda = self.config.decay.base_lambda;
        let id = params.id.clone();
        let who = self.caller_provenance();
        // M2: validate importance early before opening a transaction.
        let new_importance: Option<crate::types::Importance> = match params.importance.as_deref() {
            None => None,
            Some(s) => match s.parse::<crate::types::Importance>() {
                Ok(imp) => Some(imp),
                Err(_) => {
                    return Err(crate::types::ReinError::Config(format!(
                        "invalid importance {:?}: must be one of low, medium, high, critical",
                        s
                    ))
                    .with_kind(crate::types::OpsErrorKind::BadRequest))
                }
            },
        };
        self.with_store(|store| {
            // H2: wrap read-modify-write in BEGIN IMMEDIATE to prevent lost updates.
            let conn = store.conn();
            conn.execute_batch("BEGIN IMMEDIATE")?;
            let result = (|| -> ReinResult<UpdateOutput> {
                // Asked once, inside the transaction, before the id is
                // looked up; `store.update` below runs inside this scope.
                let _hub = store.guard_memory_write()?;
                let mut memory = store.get(&id)?;
                // Same size bound as `rein_store`, applied to growth only:
                // `content` is a required field, so a row that is already
                // over the bound must stay updatable (importance change,
                // unchanged or shorter content) — it just cannot grow.
                if params.content.len() > MAX_MEMORY_CONTENT_BYTES
                    && params.content.len() > memory.content.len()
                {
                    return Err(content_too_large());
                }
                let content_changed = memory.content != params.content;
                memory.content = params.content.clone();
                memory.summary = params
                    .content
                    .chars()
                    .take(crate::types::SUMMARY_MAX_CHARS)
                    .collect();
                if let Some(imp) = new_importance {
                    memory.importance = imp;
                    memory.layer = imp.auto_layer();
                    memory.decay_lambda = base_lambda * imp.decay_factor();
                }
                memory.updated_at = chrono::Utc::now();
                store.update(&memory)?;
                // Whoever rewrote the content contributed to it; recorded
                // in the same transaction as the rewrite. An update that
                // leaves the content as it was (importance only, or the
                // same text again) contributed nothing.
                if content_changed {
                    store.record_provenance_with_tip(&id, &who)?;
                }
                Ok(UpdateOutput {
                    id: id.clone(),
                    updated: true,
                })
            })();
            match result {
                Ok(out) => {
                    conn.execute_batch("COMMIT")?;
                    Ok(out)
                }
                Err(e) => {
                    let _ = conn.execute_batch("ROLLBACK");
                    Err(e)
                }
            }
        })
    }

    #[op(
        name = "timeline",
        category = "knowledge",
        description = "Chronological timeline of knowledge events: episodes, concept revisions, memory creation. Supports date-range filtering.",
        cli(name = "timeline"),
        mcp(name = "rein_timeline")
    )]
    pub fn timeline(&self, params: TimelineParams) -> ReinResult<TimelineOutput> {
        let limit = params.limit.unwrap_or(20).min(200);
        let from = params.from.as_deref().and_then(parse_dt_start);
        let to = params.to.as_deref().and_then(parse_dt_end);
        if params.from.is_some() && from.is_none() {
            return Err(crate::types::ReinError::Config(format!(
                "invalid 'from' date format: {:?}",
                params.from
            ))
            .with_kind(crate::types::OpsErrorKind::BadRequest));
        }
        if params.to.is_some() && to.is_none() {
            return Err(crate::types::ReinError::Config(format!(
                "invalid 'to' date format: {:?}",
                params.to
            ))
            .with_kind(crate::types::OpsErrorKind::BadRequest));
        }

        self.with_store(|store| {
            let mut events: Vec<(chrono::DateTime<chrono::Utc>, String)> = Vec::new();

            let episodes = match (from, to) {
                (Some(f), Some(t)) => store.get_episodes_in_range(f, t)?,
                (Some(f), None) => store.get_episodes_in_range(
                    f,
                    chrono::Utc::now() + chrono::Duration::days(1),
                )?,
                (None, Some(t)) => store.get_episodes_in_range(
                    chrono::DateTime::parse_from_rfc3339("2000-01-01T00:00:00Z")
                        .unwrap()
                        .with_timezone(&chrono::Utc),
                    t,
                )?,
                (None, None) => store.list_episodes(limit)?,
            };
            for ep in &episodes {
                let decisions = if ep.decisions.is_empty() {
                    String::new()
                } else {
                    format!(" | decisions: {}", ep.decisions.join(", "))
                };
                events.push((
                    ep.created_at,
                    format!(
                        "[episode] {} — {} concepts, {} memories{}",
                        ep.title,
                        ep.concept_ids.len(),
                        ep.memory_ids.len(),
                        decisions
                    ),
                ));
            }

            {
                let mut where_clauses = Vec::new();
                let mut param_values: Vec<String> = Vec::new();
                if let Some(f) = from {
                    param_values.push(f.to_rfc3339());
                    where_clauses.push(format!("r.created_at >= ?{}", param_values.len()));
                }
                if let Some(t) = to {
                    param_values.push(t.to_rfc3339());
                    where_clauses.push(format!("r.created_at <= ?{}", param_values.len()));
                }
                let where_str = if where_clauses.is_empty() {
                    String::new()
                } else {
                    format!(" WHERE {}", where_clauses.join(" AND "))
                };
                let rev_sql = format!(
                    "SELECT r.revision, r.definition, r.created_at, c.name, c.memoir_id \
                     FROM concept_revisions r JOIN concepts c ON r.concept_id = c.id{} \
                     ORDER BY r.created_at DESC LIMIT {}",
                    where_str, limit
                );
                if let Ok(mut stmt) = store.conn().prepare(&rev_sql) {
                    let extract =
                        |row: &rusqlite::Row| -> rusqlite::Result<(u32, String, String, String)> {
                            Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
                        };
                    let collected: Vec<_> = match param_values.len() {
                        0 => stmt
                            .query_map([], extract)
                            .map(|rows| rows.filter_map(|r| r.ok()).collect())
                            .unwrap_or_default(),
                        1 => stmt
                            .query_map(rusqlite::params![param_values[0]], extract)
                            .map(|rows| rows.filter_map(|r| r.ok()).collect())
                            .unwrap_or_default(),
                        _ => stmt
                            .query_map(
                                rusqlite::params![param_values[0], param_values[1]],
                                extract,
                            )
                            .map(|rows| rows.filter_map(|r| r.ok()).collect())
                            .unwrap_or_default(),
                    };
                    for (rev, def, created_str, name) in collected {
                        if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(&created_str) {
                            let short_def: String = def.chars().take(80).collect();
                            events.push((
                                dt.with_timezone(&chrono::Utc),
                                format!("[revision] {} r{}: {}", name, rev, short_def),
                            ));
                        }
                    }
                }
            }

            let mem_events: Vec<(chrono::DateTime<chrono::Utc>, String, String, String)> =
                if from.is_some() || to.is_some() {
                    let mut where_parts = Vec::new();
                    let mut param_values: Vec<String> = Vec::new();
                    if let Some(f) = from {
                        where_parts.push(format!("created_at >= ?{}", param_values.len() + 1));
                        param_values.push(f.to_rfc3339());
                    }
                    if let Some(t) = to {
                        where_parts.push(format!("created_at <= ?{}", param_values.len() + 1));
                        param_values.push(t.to_rfc3339());
                    }
                    let sql = format!(
                        "SELECT topic, summary, created_at FROM memories WHERE {} ORDER BY created_at DESC LIMIT {}",
                        where_parts.join(" AND "),
                        limit
                    );
                    let mut stmt = store
                        .conn()
                        .prepare(&sql)
                        .map_err(crate::types::ReinError::Database)?;
                    let rows: Vec<_> = match param_values.len() {
                        1 => stmt
                            .query_map(rusqlite::params![param_values[0]], |row| {
                                Ok((
                                    row.get::<_, String>(0)?,
                                    row.get::<_, String>(1)?,
                                    row.get::<_, String>(2)?,
                                ))
                            })
                            .map_err(crate::types::ReinError::Database)?
                            .filter_map(|r| r.ok())
                            .collect(),
                        2 => stmt
                            .query_map(
                                rusqlite::params![param_values[0], param_values[1]],
                                |row| {
                                    Ok((
                                        row.get::<_, String>(0)?,
                                        row.get::<_, String>(1)?,
                                        row.get::<_, String>(2)?,
                                    ))
                                },
                            )
                            .map_err(crate::types::ReinError::Database)?
                            .filter_map(|r| r.ok())
                            .collect(),
                        _ => Vec::new(),
                    };
                    rows.into_iter()
                        .filter_map(|(topic, summary, created_str)| {
                            chrono::DateTime::parse_from_rfc3339(&created_str).ok().map(
                                |dt| {
                                    (
                                        dt.with_timezone(&chrono::Utc),
                                        topic.clone(),
                                        summary.clone(),
                                        created_str.clone(),
                                    )
                                },
                            )
                        })
                        .collect()
                } else {
                    store
                        .recent(limit)?
                        .iter()
                        .map(|m| {
                            (
                                m.created_at,
                                m.topic.clone(),
                                m.summary.clone(),
                                m.created_at.to_rfc3339(),
                            )
                        })
                        .collect()
                };
            for (dt, topic, summary, _) in &mem_events {
                events.push((*dt, format!("[memory] [{}] {}", topic, summary)));
            }

            events.sort_by_key(|e| std::cmp::Reverse(e.0));
            events.truncate(limit);
            Ok(TimelineOutput { events })
        })
    }

    #[op(
        name = "concept_history",
        category = "knowledge",
        description = "Show revision history of a concept — when and how its definition changed over time.",
        cli(name = "concept-history"),
        mcp(name = "rein_concept_history")
    )]
    pub fn concept_history(
        &self,
        params: ConceptHistoryParams,
    ) -> ReinResult<ConceptHistoryOutput> {
        let limit = params.limit.unwrap_or(10).min(100);
        self.with_store(|store| {
            let current = store
                .get_concept(&params.memoir, &params.name)?
                .ok_or_else(|| {
                    crate::types::ReinError::NotFound(format!(
                        "concept '{}' not found",
                        params.name
                    ))
                })?;
            let history = store.get_concept_history(&params.memoir, &params.name, limit)?;
            Ok(ConceptHistoryOutput {
                current_name: current.name,
                current_revision: current.revision,
                current_confidence: current.confidence,
                current_definition: current.definition,
                living_summary: current.living_summary,
                living_summary_updated_at: current
                    .living_summary_updated_at
                    .map(|dt| dt.to_rfc3339()),
                living_summary_source_revision: current.living_summary_source_revision,
                history: history
                    .into_iter()
                    .map(|rev| ConceptRevisionSummary {
                        revision: rev.revision,
                        created_at: rev.created_at,
                        episode_id: rev.episode_id,
                        definition: rev.definition,
                    })
                    .collect(),
            })
        })
    }

    #[op(
        name = "list_topics",
        category = "memory",
        description = "List all unique topics across stored memories.",
        cli(name = "topics"),
        mcp(name = "rein_list_topics"),
        rest(method = "GET", path = "/api/topics")
    )]
    pub fn list_topics(&self, _params: ListTopicsParams) -> ReinResult<ListTopicsOutput> {
        let compact = self.compact();
        self.with_store(|store| {
            let topics = store.list_topics()?;
            Ok(ListTopicsOutput { topics, compact })
        })
    }

    #[op(
        name = "recent",
        category = "memory",
        description = "Show the most recently created memories ordered by creation time.",
        cli(name = "recent"),
        mcp(name = "rein_recent"),
        rest(method = "GET", path = "/api/recent")
    )]
    pub fn recent(&self, params: RecentParams) -> ReinResult<RecentOutput> {
        let limit = params.limit.unwrap_or(20).clamp(1, 100);
        let compact = self.compact();
        self.with_store(|store| {
            let memories = store.recent(limit)?;
            Ok(RecentOutput { memories, compact })
        })
    }

    #[op(
        name = "forget",
        category = "memory",
        description = "Permanently delete a memory by ID. Removes rows from memories + fts_memories + vec_memories + any related KG links. Irreversible.",
        mutating = true,
        cli(name = "forget"),
        mcp(name = "rein_forget"),
        rest(method = "DELETE", path = "/api/memories/{id}"),
        auth = "mutation_marker"
    )]
    pub fn forget(&self, params: ForgetParams) -> ReinResult<ForgetOutput> {
        let id = params.id.clone();
        self.with_store(|store| {
            // Hub outbox: the id is flagged as forgotten in the delete's own
            // transaction, so the push sends `forget` and not a plain
            // withdraw, whatever another process does in between. When the
            // flag cannot be written the forget fails and nothing is
            // deleted.
            store.delete_forgetting(&id)?;
            Ok(ForgetOutput {
                id: id.clone(),
                deleted: true,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use tempfile::TempDir;

    fn runtime_with_empty_db() -> (Arc<OpsRuntime>, TempDir) {
        let tmp = TempDir::new().expect("tempdir");
        let mut config = crate::config::ReinConfig::default();
        config.database.path = tmp
            .path()
            .join("memories.db")
            .to_string_lossy()
            .into_owned();
        let config = Arc::new(config);
        let _ = config.open_store().expect("open store applies migrations");
        (Arc::new(OpsRuntime::for_rest(config)), tmp)
    }

    /// A runtime over an empty tempdir database, with the given MCP client
    /// label.
    fn labelled_runtime(label: Option<&str>) -> (OpsRuntime, TempDir) {
        let tmp = TempDir::new().expect("tempdir");
        let mut config = crate::config::ReinConfig::default();
        config.database.path = tmp
            .path()
            .join("memories.db")
            .to_string_lossy()
            .into_owned();
        let config = Arc::new(config);
        let _ = config.open_store().expect("open store applies migrations");
        let runtime = OpsRuntime::for_mcp(config).with_client_label(label.map(str::to_string));
        (runtime, tmp)
    }

    #[test]
    fn recall_rejects_unparseable_time_bounds() {
        let (runtime, _tmp) = runtime_with_empty_db();
        for (from, to) in [
            (Some("last tuesday".to_string()), None),
            (None, Some("2026-13-45".to_string())),
        ] {
            let err = runtime
                .recall(RecallMemoryParams {
                    query: "anything".into(),
                    from: from.clone(),
                    to: to.clone(),
                    ..Default::default()
                })
                .expect_err("invalid bound must be rejected");
            assert_eq!(
                err.kind(),
                crate::types::OpsErrorKind::BadRequest,
                "{from:?} {to:?}"
            );
        }
    }

    #[test]
    fn time_bounds_ignore_surrounding_whitespace() {
        assert_eq!(parse_dt_start(" 2026-01-01"), parse_dt_start("2026-01-01"));
        assert!(parse_dt_start(" 2026-01-01").is_some());
        assert_eq!(parse_dt_end("2026-01-01 "), parse_dt_end("2026-01-01"));
        assert!(parse_dt_end("\t2026-01-01T12:00:00Z\n").is_some());
    }

    fn stored_keywords(runtime: &OpsRuntime, id: &str) -> Vec<String> {
        let store = runtime.config().open_store().expect("open store");
        store.get(id).expect("memory exists").keywords
    }

    /// `(agent, project)` pairs recorded for a memory. Every row in these
    /// tests comes from an MCP client name, so its origin must be `client`.
    fn contributors(runtime: &OpsRuntime, id: &str) -> Vec<(String, String)> {
        let store = runtime.config().open_store().expect("open store");
        store
            .provenance_for(id)
            .expect("provenance rows")
            .into_iter()
            .map(|row| {
                assert_eq!(row.origin, "client");
                (row.agent, row.project)
            })
            .collect()
    }

    #[test]
    fn manual_store_records_client_label_without_adding_keywords() {
        let (runtime, _tmp) = labelled_runtime(Some("claude-desktop"));
        let runtime = runtime.with_project_from_cwd(false);
        let out = runtime
            .store_memory(StoreMemoryParams {
                topic: "editor".into(),
                content: "The team standard is four-space indentation in TOML files.".into(),
                importance: None,
                keywords: Some(vec!["toml".into()]),
            })
            .unwrap();
        assert_eq!(stored_keywords(&runtime, &out.id), vec!["toml"]);
        assert_eq!(
            contributors(&runtime, &out.id),
            vec![("claude-desktop".to_string(), String::new())]
        );
    }

    #[test]
    fn manual_store_with_the_cwd_flag_records_one_contributor_and_no_project_keyword() {
        let (runtime, _tmp) = labelled_runtime(Some("claude-desktop"));
        let runtime = runtime.with_project_from_cwd(true);
        let out = runtime
            .store_memory(StoreMemoryParams {
                topic: "editor".into(),
                content: "Markdown files in this team wrap at eighty columns.".into(),
                importance: None,
                keywords: None,
            })
            .unwrap();
        assert_eq!(stored_keywords(&runtime, &out.id), Vec::<String>::new());
        // The project comes from the process working directory, which a
        // test does not control: only the agent column is asserted.
        let rows = contributors(&runtime, &out.id);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].0, "claude-desktop");
    }

    #[test]
    fn manual_store_over_http_records_no_environment_agent() {
        // The server process's own label says nothing about an HTTP caller.
        // Whatever label this test process has (the environment is shared
        // with other tests, so it is not set here), none may be recorded;
        // `manual_provenance_prefers_the_client_…` pins the rule itself.
        let (runtime, _tmp) = labelled_runtime(None);
        let runtime = runtime.with_project_from_cwd(false);
        let out = runtime
            .store_memory(StoreMemoryParams {
                topic: "editor".into(),
                content: "Shell scripts in this team are checked with shellcheck in CI.".into(),
                importance: None,
                keywords: Some(vec!["shell".into()]),
            })
            .unwrap();
        assert_eq!(stored_keywords(&runtime, &out.id), vec!["shell"]);
        assert_eq!(contributors(&runtime, &out.id), Vec::new());
    }

    /// `(agent, origin)` of every row of a memory. The project of a local
    /// process comes from the working directory of the test run, which the
    /// test does not control, so it is left out.
    fn agents_with_origin(runtime: &OpsRuntime, id: &str) -> Vec<(String, String)> {
        let store = runtime.config().open_store().expect("open store");
        store
            .provenance_for(id)
            .expect("provenance rows")
            .into_iter()
            .map(|row| (row.agent, row.origin))
            .collect()
    }

    /// The label of the process environment names the caller only when the
    /// caller started this process. With the label injected, a store and an
    /// update through a runtime that is not a local process must record
    /// nobody, whatever the environment of the test run is.
    #[test]
    fn store_and_update_over_http_ignore_the_process_label() {
        let (runtime, _tmp) = labelled_runtime(None);
        let runtime = runtime
            .with_project_from_cwd(false)
            .with_runtime_label("codex");
        assert!(runtime.caller_provenance().is_empty());
        let out = runtime
            .store_memory(StoreMemoryParams {
                topic: "editor".into(),
                content: "Dockerfiles in this team pin base images by digest.".into(),
                importance: None,
                keywords: None,
            })
            .unwrap();
        assert_eq!(agents_with_origin(&runtime, &out.id), Vec::new());
        runtime
            .update(UpdateParams {
                id: out.id.clone(),
                content: "Dockerfiles in this team pin base images by digest, never by tag.".into(),
                importance: None,
            })
            .unwrap();
        assert_eq!(agents_with_origin(&runtime, &out.id), Vec::new());
    }

    /// The same calls through a local process record that label as `local`.
    #[test]
    fn store_and_update_by_a_local_process_record_the_process_label() {
        let (runtime, _tmp) = labelled_runtime(None);
        let runtime = runtime
            .with_project_from_cwd(true)
            .with_runtime_label("codex");
        let out = runtime
            .store_memory(StoreMemoryParams {
                topic: "editor".into(),
                content: "Makefiles in this team declare every phony target.".into(),
                importance: None,
                keywords: None,
            })
            .unwrap();
        let local = |agent: &str| (agent.to_string(), "local".to_string());
        assert_eq!(agents_with_origin(&runtime, &out.id), vec![local("codex")]);

        let updater = OpsRuntime::for_cli(Arc::new(runtime.config().clone()))
            .with_runtime_label("Grok-Build@run2");
        updater
            .update(UpdateParams {
                id: out.id.clone(),
                content: "Makefiles in this team declare every phony target up front.".into(),
                importance: None,
            })
            .unwrap();
        let mut rows = agents_with_origin(&runtime, &out.id);
        rows.sort();
        assert_eq!(rows, vec![local("codex"), local("grok-build")]);

        // A client name still wins over the process label, as `client`.
        let named = sibling_runtime(&runtime, Some("claude-desktop")).with_runtime_label("codex");
        assert_eq!(
            named.caller_provenance().agent.as_deref(),
            Some("claude-desktop")
        );
        assert_eq!(
            named.caller_provenance().origin,
            crate::store::provenance::ProvenanceOrigin::Client
        );
    }

    /// A second runtime over the same database as `runtime`.
    fn sibling_runtime(runtime: &OpsRuntime, label: Option<&str>) -> OpsRuntime {
        OpsRuntime::for_mcp(Arc::new(runtime.config().clone()))
            .with_client_label(label.map(str::to_string))
            .with_project_from_cwd(false)
    }

    #[test]
    fn update_records_the_caller_and_keeps_the_earlier_contributor() {
        let (runtime, _tmp) = labelled_runtime(Some("codex"));
        let runtime = runtime.with_project_from_cwd(false);
        let out = runtime
            .store_memory(StoreMemoryParams {
                topic: "editor".into(),
                content: "YAML files in this team use two-space indentation.".into(),
                importance: None,
                keywords: Some(vec!["yaml".into()]),
            })
            .unwrap();

        let updater = sibling_runtime(&runtime, Some("claude-desktop"));
        let updated = updater
            .update(UpdateParams {
                id: out.id.clone(),
                content: "YAML files in this team use two-space indentation, never tabs.".into(),
                importance: None,
            })
            .unwrap();
        assert!(updated.updated);

        let mut rows = contributors(&runtime, &out.id);
        rows.sort();
        assert_eq!(
            rows,
            vec![
                ("claude-desktop".to_string(), String::new()),
                ("codex".to_string(), String::new()),
            ]
        );
        assert_eq!(stored_keywords(&runtime, &out.id), vec!["yaml"]);
    }

    /// Only a rewrite of the content makes the caller a contributor.
    #[test]
    fn update_that_leaves_the_content_alone_records_nobody() {
        let (runtime, _tmp) = labelled_runtime(Some("codex"));
        let runtime = runtime.with_project_from_cwd(false);
        let content = "TOML files in this team keep keys in alphabetical order.";
        let out = runtime
            .store_memory(StoreMemoryParams {
                topic: "editor".into(),
                content: content.into(),
                importance: None,
                keywords: None,
            })
            .unwrap();
        let author = vec![("codex".to_string(), String::new())];

        let updater = sibling_runtime(&runtime, Some("claude-desktop"));
        // Identical content.
        updater
            .update(UpdateParams {
                id: out.id.clone(),
                content: content.into(),
                importance: None,
            })
            .unwrap();
        assert_eq!(contributors(&runtime, &out.id), author);
        // Identical content with a new importance: the importance changes,
        // the contributors do not.
        updater
            .update(UpdateParams {
                id: out.id.clone(),
                content: content.into(),
                importance: Some("critical".into()),
            })
            .unwrap();
        assert_eq!(contributors(&runtime, &out.id), author);
        let store = runtime.config().open_store().expect("open store");
        assert_eq!(
            store.get(&out.id).unwrap().importance,
            crate::types::Importance::Critical
        );
        drop(store);

        // A real rewrite still records the caller.
        updater
            .update(UpdateParams {
                id: out.id.clone(),
                content: format!("{content} Tables too."),
                importance: None,
            })
            .unwrap();
        let mut rows = contributors(&runtime, &out.id);
        rows.sort();
        assert_eq!(
            rows,
            vec![
                ("claude-desktop".to_string(), String::new()),
                ("codex".to_string(), String::new()),
            ]
        );
    }

    #[test]
    fn update_of_a_superseded_memory_records_the_caller_on_the_live_tip_too() {
        let (runtime, _tmp) = labelled_runtime(None);
        let runtime = runtime.with_project_from_cwd(false);
        let store_one = |content: &str| {
            runtime
                .store_memory(StoreMemoryParams {
                    topic: format!("topic-{}", content.len()),
                    content: content.into(),
                    importance: None,
                    keywords: None,
                })
                .unwrap()
                .id
        };
        let old = store_one("Backups of the staging database run nightly at two.");
        let new = store_one("The office printer queue is cleared every Friday afternoon by hand.");
        assert_ne!(old, new);
        {
            let store = runtime.config().open_store().expect("open store");
            store.mark_superseded(&old, &new).unwrap();
        }

        let updater = sibling_runtime(&runtime, Some("claude-desktop"));
        updater
            .update(UpdateParams {
                id: old.clone(),
                content: "Backups of the staging database run nightly at three.".into(),
                importance: None,
            })
            .unwrap();

        let expected = vec![("claude-desktop".to_string(), String::new())];
        assert_eq!(contributors(&runtime, &old), expected);
        assert_eq!(contributors(&runtime, &new), expected);
    }

    #[test]
    fn update_over_http_without_a_client_label_records_nobody() {
        let (runtime, _tmp) = labelled_runtime(None);
        let runtime = runtime.with_project_from_cwd(false);
        let out = runtime
            .store_memory(StoreMemoryParams {
                topic: "editor".into(),
                content: "JSON fixtures in this team are sorted by key.".into(),
                importance: None,
                keywords: None,
            })
            .unwrap();
        runtime
            .update(UpdateParams {
                id: out.id.clone(),
                content: "JSON fixtures in this team are sorted by key and pretty-printed.".into(),
                importance: None,
            })
            .unwrap();
        assert_eq!(contributors(&runtime, &out.id), Vec::new());
    }

    #[test]
    fn manual_provenance_prefers_the_client_and_trusts_the_environment_only_locally() {
        use crate::store::provenance::ProvenanceOrigin;
        let project = || Some("github.com/acme/app".to_string());
        let got = manual_provenance(Some("claude-desktop"), true, "codex", project());
        assert_eq!(got.agent.as_deref(), Some("claude-desktop"));
        assert_eq!(got.project, project());
        assert_eq!(got.origin, ProvenanceOrigin::Client);
        let got = manual_provenance(Some("  "), true, "codex", None);
        assert_eq!(got.agent.as_deref(), Some("codex"));
        assert_eq!(got.project, None);
        assert_eq!(got.origin, ProvenanceOrigin::Local);
        // Not a local process: neither the environment label nor a project.
        let got = manual_provenance(None, false, "codex", project());
        assert!(got.is_empty());
        let got = manual_provenance(Some("claude-desktop"), false, "codex", project());
        assert_eq!(got.agent.as_deref(), Some("claude-desktop"));
        assert_eq!(got.project, None);
        assert_eq!(got.origin, ProvenanceOrigin::Client);
        // An unidentified local process records nobody.
        assert!(manual_provenance(None, true, "unknown-agent", None).is_empty());
        // A local process known only by its checkout is still local.
        let got = manual_provenance(None, true, "unknown-agent", project());
        assert_eq!(
            got.normalized(),
            (String::new(), "github.com/acme/app".to_string())
        );
        assert_eq!(got.origin, ProvenanceOrigin::Local);
    }

    #[test]
    fn only_the_rest_surface_starts_without_the_cwd_project() {
        let config = Arc::new(crate::config::ReinConfig::default());
        assert!(OpsRuntime::for_cli(config.clone()).project_from_cwd);
        assert!(OpsRuntime::for_mcp(config.clone()).project_from_cwd);
        assert!(!OpsRuntime::for_rest(config.clone()).project_from_cwd);
        assert!(
            OpsRuntime::for_rest(config)
                .with_project_from_cwd(true)
                .project_from_cwd
        );
    }

    #[test]
    fn caller_supplied_agent_keyword_is_not_provenance() {
        let (runtime, _tmp) = labelled_runtime(Some("claude-desktop"));
        let runtime = runtime.with_project_from_cwd(false);
        let out = runtime
            .store_memory(StoreMemoryParams {
                topic: "editor".into(),
                content: "Line length limit for Rust sources in this team is one hundred.".into(),
                importance: None,
                keywords: Some(vec![
                    "agent:someone-else".into(),
                    "project:github.com/someone/else".into(),
                ]),
            })
            .unwrap();
        assert_eq!(
            stored_keywords(&runtime, &out.id),
            vec!["agent:someone-else", "project:github.com/someone/else"]
        );
        assert_eq!(
            contributors(&runtime, &out.id),
            vec![("claude-desktop".to_string(), String::new())]
        );
    }

    #[test]
    fn update_rejects_content_over_the_store_limit() {
        let (runtime, _tmp) = runtime_with_empty_db();
        let original = "The deploy pipeline uses blue-green releases";
        let id = {
            let store = runtime.config().open_store().expect("open store");
            let memory = crate::ops::build_memory(
                runtime.config(),
                "deploy".to_string(),
                original.to_string(),
                crate::types::Importance::Medium,
                vec![],
                crate::types::Source::Manual,
            );
            store.store(memory).expect("seed memory")
        };

        // Just over the bound, in multi-byte characters.
        let oversized = "记".repeat(MAX_MEMORY_CONTENT_BYTES / 3 + 1);
        assert!(oversized.len() > MAX_MEMORY_CONTENT_BYTES);
        let err = runtime
            .update(UpdateParams {
                id: id.clone(),
                content: oversized.clone(),
                importance: None,
            })
            .expect_err("oversized update must be rejected");
        assert_eq!(err.kind(), crate::types::OpsErrorKind::BadRequest);

        // `rein_store` rejects the same content with the same error kind.
        let store_err = runtime
            .store_memory(StoreMemoryParams {
                content: oversized,
                ..Default::default()
            })
            .expect_err("oversized store must be rejected");
        assert_eq!(store_err.kind(), err.kind());

        // The stored memory is untouched.
        let store = runtime.config().open_store().expect("open store");
        assert_eq!(store.get(&id).expect("memory exists").content, original);

        // A row already over the bound can still be updated with the same
        // or shorter content (here: an importance change), but cannot grow.
        let legacy_content = "legacy note ".repeat(MAX_MEMORY_CONTENT_BYTES / 12 + 100);
        assert!(legacy_content.len() > MAX_MEMORY_CONTENT_BYTES);
        let legacy = crate::ops::build_memory(
            runtime.config(),
            "legacy".to_string(),
            legacy_content.clone(),
            crate::types::Importance::Low,
            vec![],
            crate::types::Source::Manual,
        );
        let legacy_id = store.store(legacy).expect("seed legacy memory");
        drop(store);

        runtime
            .update(UpdateParams {
                id: legacy_id.clone(),
                content: legacy_content.clone(),
                importance: Some("high".to_string()),
            })
            .expect("unchanged oversized content must still be updatable");
        let grow_err = runtime
            .update(UpdateParams {
                id: legacy_id.clone(),
                content: format!("{legacy_content}more"),
                importance: None,
            })
            .expect_err("an oversized row must not grow");
        assert_eq!(grow_err.kind(), crate::types::OpsErrorKind::BadRequest);

        let store = runtime.config().open_store().expect("open store");
        let after = store.get(&legacy_id).expect("legacy memory exists");
        assert_eq!(after.importance, crate::types::Importance::High);
        assert_eq!(after.content, legacy_content);
    }

    /// The forget op flags a memory the hub holds in the transaction that
    /// deletes it, so the push sends `forget`; one the hub never had is
    /// flagged too but sends nothing; and a delete that fails takes the
    /// flag back with it.
    #[test]
    fn forget_flags_a_memory_the_hub_holds_before_deleting_it() {
        use crate::hub::outbox::{pending, resolve, settle, Resolution};
        use crate::hub::protocol::PushStatus;
        use crate::hub::state;

        let (runtime, _tmp) = runtime_with_empty_db();
        let store = runtime.config().open_store().expect("open store");
        state::set(store.conn(), state::KEY_ENABLED, "1").expect("enable");
        state::set(store.conn(), state::KEY_EVER_ENABLED, "1").expect("ever enabled");
        let mut ids = Vec::new();
        for text in ["held", "never sent", "delete refused"] {
            let memory = crate::ops::build_memory(
                runtime.config(),
                "hub".to_string(),
                text.to_string(),
                crate::types::Importance::Medium,
                vec![],
                crate::types::Source::Manual,
            );
            let id = store.store(memory).expect("store");
            store
                .conn()
                .execute(
                    "UPDATE memories SET layer = 'LTM' WHERE id = ?1",
                    rusqlite::params![id],
                )
                .expect("promote");
            ids.push(id);
        }
        let (held, unsent, refused) = (ids[0].clone(), ids[1].clone(), ids[2].clone());
        // The hub accepts the first and the third.
        for p in pending(&store, 10).expect("pending") {
            if p.memory_id == unsent {
                continue;
            }
            let r = resolve(&store, &p, true).expect("resolve");
            assert!(matches!(r, Resolution::Upsert { .. }));
            settle(&store, &p, &r, Some(PushStatus::Stored)).expect("settle");
        }
        let entry = |id: &str| {
            pending(&store, 10)
                .expect("pending")
                .into_iter()
                .find(|p| p.memory_id == id)
        };

        runtime
            .forget(ForgetParams { id: held.clone() })
            .expect("forget a held memory");
        let p = entry(&held).expect("outbox row for the forgotten memory");
        assert!(p.forgotten);
        assert!(matches!(
            resolve(&store, &p, false).expect("resolve"),
            Resolution::Forget { .. }
        ));

        runtime
            .forget(ForgetParams { id: unsent.clone() })
            .expect("forget a memory the hub never had");
        let p = entry(&unsent).expect("its outbox row is still there");
        assert!(p.forgotten, "its first upsert might have been in flight");
        assert!(matches!(
            resolve(&store, &p, false).expect("resolve"),
            Resolution::Nothing
        ));

        store
            .conn()
            .execute_batch(
                "CREATE TRIGGER refuse_delete BEFORE DELETE ON memories
                 BEGIN SELECT RAISE(ABORT, 'refused'); END;",
            )
            .expect("trigger");
        runtime
            .forget(ForgetParams {
                id: refused.clone(),
            })
            .expect_err("the delete is refused");
        assert!(store.get(&refused).is_ok(), "the row is still there");
        assert!(
            entry(&refused).is_none(),
            "the flag is written in the delete's transaction and went with it"
        );
    }

    /// A forget that cannot be recorded for the hub fails on the op with
    /// an error that says so and that REST answers with its text (409, not
    /// the generic 500 body); MCP returns the same text. It names no
    /// memory.
    #[test]
    fn a_forget_that_cannot_be_recorded_for_the_hub_says_so() {
        use crate::hub::state;

        let (runtime, _tmp) = runtime_with_empty_db();
        let store = runtime.config().open_store().expect("open store");
        state::set(store.conn(), state::KEY_EVER_ENABLED, "1").expect("ever enabled");
        let memory = crate::ops::build_memory(
            runtime.config(),
            "hub".to_string(),
            "to forget".to_string(),
            crate::types::Importance::Medium,
            vec![],
            crate::types::Source::Manual,
        );
        let id = store.store(memory).expect("store");
        // A table the note cannot read. (A table that is missing would be
        // recreated by the open the op starts with: `heal_hub_tables`.)
        store
            .conn()
            .execute_batch("DROP TABLE hub_sent; CREATE TABLE hub_sent (other TEXT);")
            .expect("replace the table");

        let error = runtime
            .forget(ForgetParams { id: id.clone() })
            .expect_err("the forget is refused");
        // What REST does with it: the status of its kind, and for a status
        // that is not 5xx the error's own text as the body.
        let status = error.kind().status_code();
        assert_eq!(status, hyper::StatusCode::CONFLICT);
        assert!(!status.is_server_error());
        // What MCP returns, and REST as `error`.
        let text = error.to_string();
        assert_eq!(
            text,
            format!("config error: {}", crate::hub::outbox::FORGET_NOTE_FAILED)
        );
        assert!(text.contains("hub outbox"), "{text}");
        assert!(
            !text.contains(&id) && !text.contains("memories.db"),
            "{text}"
        );
        assert!(store.get(&id).is_ok(), "nothing was deleted");
    }

    /// Hub sync enabled on the runtime's database, three long-term
    /// memories the hub has acknowledged. Returns a second connection.
    fn hub_with_held_memories(
        runtime: &OpsRuntime,
        texts: &[&str],
    ) -> (crate::store::SqliteStore, Vec<String>) {
        use crate::hub::outbox::{pending, resolve, settle};
        use crate::hub::protocol::PushStatus;
        use crate::hub::state;
        let store = runtime.config().open_store().expect("open store");
        state::set(store.conn(), state::KEY_ENABLED, "1").expect("enable");
        state::set(store.conn(), state::KEY_EVER_ENABLED, "1").expect("ever enabled");
        let mut ids = Vec::new();
        for text in texts {
            let memory = crate::ops::build_memory(
                runtime.config(),
                "hub".to_string(),
                text.to_string(),
                crate::types::Importance::Medium,
                vec![],
                crate::types::Source::Manual,
            );
            let id = store.store(memory).expect("store");
            store
                .conn()
                .execute(
                    "UPDATE memories SET layer = 'LTM' WHERE id = ?1",
                    rusqlite::params![id],
                )
                .expect("promote");
            ids.push(id);
        }
        for p in pending(&store, 100).expect("pending") {
            let r = resolve(&store, &p, true).expect("resolve");
            settle(&store, &p, &r, Some(PushStatus::Stored)).expect("settle");
        }
        (store, ids)
    }

    /// What a push in another process does with everything that is pending:
    /// resolve, then settle what needs no send. Returns the kinds of items
    /// it would send for `id`.
    fn other_process_pass(other: &crate::store::SqliteStore, id: &str) -> Vec<&'static str> {
        use crate::hub::outbox::{pending, resolve, settle, Resolution};
        let mut kinds = Vec::new();
        for p in pending(other, 100).expect("pending") {
            let r = resolve(other, &p, false).expect("resolve");
            match &r {
                Resolution::Nothing => settle(other, &p, &r, None).expect("settle"),
                Resolution::Forget { .. } if p.memory_id == id => kinds.push("forget"),
                Resolution::Withdraw { .. } if p.memory_id == id => kinds.push("withdraw"),
                Resolution::Upsert { .. } if p.memory_id == id => kinds.push("upsert"),
                _ => {}
            }
        }
        kinds
    }

    /// Forgetting an id whose row is already gone (pruned, say) while the
    /// hub still holds it: the op reports that there is no such memory, and
    /// the hub is told to forget it all the same.
    #[test]
    fn forgetting_an_id_whose_row_is_gone_still_reaches_the_hub() {
        let (runtime, _tmp) = runtime_with_empty_db();
        let (store, ids) = hub_with_held_memories(&runtime, &["pruned later"]);
        store.delete(&ids[0]).expect("pruned without a forget");
        assert_eq!(other_process_pass(&store, &ids[0]), ["withdraw"]);
        runtime
            .forget(ForgetParams { id: ids[0].clone() })
            .expect_err("no such memory any more");
        assert_eq!(other_process_pass(&store, &ids[0]), ["forget"]);
    }
}
