//! Session-category op handlers (Phase 2.2: ingest_session).
//!
//! `rein_ingest_session` was the first MCP handler scheduled for A1 migration
//! in the session batch. It's the first real consumer of both the H3 auth
//! framework (POST with `auth = "mutation_marker"`) and the H5 JSON-body
//! prep path added in Phase 2.2 (macro branches on method to decode body
//! instead of query string).
//!
//! CLI surface stays on the legacy `rein ingest-session` command for now —
//! that subcommand reads files (`--file`, `--json-file`) which is shell-side
//! concern the op layer shouldn't touch. The op accepts content/turns
//! directly; CLI file reading happens before handing off.

use rein_macros::op;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::ops::{IntoCliText, IntoJson, IntoMarkdown, OpsRuntime};
use crate::types::{IngestReport, ReinError, ReinResult, SessionIngest, SessionTurn};

/// Maximum aggregate payload accepted by `ingest_session`. Mirrors the
/// pre-migration MCP handler's 500 KB ceiling — ingest artifacts above this
/// size are bugs upstream, not legitimate workloads.
pub const INGEST_SESSION_MAX_CHARS: usize = 500_000;
/// Maximum number of structured turns per ingest call.
pub const INGEST_SESSION_MAX_TURNS: usize = 1000;

#[derive(Debug, Deserialize, JsonSchema)]
pub struct IngestSessionInput {
    /// The full session/transcript text to ingest.
    #[serde(default)]
    pub content: Option<String>,
    /// Structured role/content turn list (alternative to `content`).
    #[serde(default)]
    pub turns: Option<Vec<IngestSessionTurnInput>>,
    /// Optional session title.
    #[serde(default)]
    pub title: Option<String>,
    /// Stable session identifier if the caller wants to pin one.
    #[serde(default)]
    pub session_id: Option<String>,
    /// RFC3339 session start time (or YYYY-MM-DD).
    #[serde(default)]
    pub started_at: Option<String>,
    /// Session summary / upstream synopsis.
    #[serde(default)]
    pub summary: Option<String>,
    /// Compact summary produced upstream (e.g. /compact output).
    #[serde(default)]
    pub compact_summary: Option<String>,
    /// Tool outputs associated with the session.
    #[serde(default)]
    pub tool_outputs: Option<Vec<String>>,
    /// Label for the originating agent/runtime.
    #[serde(default)]
    pub agent_label: Option<String>,
    /// Whether this session came from a subagent.
    #[serde(default)]
    pub is_subagent: Option<bool>,
    /// If true, persist the raw artifact and queue full processing in the
    /// background. Returns immediately with queued=true and counts=0.
    #[serde(default)]
    pub async_mode: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct IngestSessionTurnInput {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct IngestSessionOutput {
    pub queued: bool,
    pub artifact_id: Option<String>,
    pub session_id: Option<String>,
    pub episode_id: Option<String>,
    pub memory_count: u32,
    pub concept_count: u32,
    pub link_count: u32,
    pub turn_count: u32,
    pub filtered_count: u32,
    pub secret_filtered_count: u32,
    pub created_count: u32,
    pub merged_count: u32,
    pub superseded_count: u32,
    pub primary_topics: Vec<String>,
    pub stored_memory_ids: Vec<String>,
}

impl From<IngestReport> for IngestSessionOutput {
    fn from(r: IngestReport) -> Self {
        Self {
            queued: r.queued,
            artifact_id: r.artifact_id,
            session_id: r.session_id,
            episode_id: r.episode_id,
            memory_count: r.memory_count,
            concept_count: r.concept_count,
            link_count: r.link_count,
            turn_count: r.turn_count,
            filtered_count: r.filtered_count,
            secret_filtered_count: r.secret_filtered_count,
            created_count: r.created_count,
            merged_count: r.merged_count,
            superseded_count: r.superseded_count,
            primary_topics: r.primary_topics,
            stored_memory_ids: r.stored_memory_ids,
        }
    }
}

impl IntoJson for IngestSessionOutput {
    fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(self).unwrap_or(serde_json::Value::Null)
    }
}

impl IntoMarkdown for IngestSessionOutput {
    fn to_markdown(&self) -> String {
        format!(
            "**Ingested session**\n\n- queued: {}\n- artifact: {}\n- episode: {}\n- memories: {}\n- concepts: {}\n- links: {}\n- turns: {}\n- filtered: {} ({} secret)\n",
            self.queued,
            self.artifact_id.as_deref().unwrap_or("-"),
            self.episode_id.as_deref().unwrap_or("-"),
            self.memory_count,
            self.concept_count,
            self.link_count,
            self.turn_count,
            self.filtered_count,
            self.secret_filtered_count,
        )
    }
}

impl IntoCliText for IngestSessionOutput {
    fn to_cli_text(&self) -> String {
        // Compact one-liner matches the pre-migration MCP text output so
        // `_ingest_ok`-style consumers that only inspect the prefix stay
        // unaffected. Full structured data is available via JSON.
        format!(
            "ok queued:{} memories:{} concepts:{} links:{} artifact:{} episode:{}",
            self.queued,
            self.memory_count,
            self.concept_count,
            self.link_count,
            self.artifact_id.as_deref().unwrap_or("-"),
            self.episode_id.as_deref().unwrap_or("-"),
        )
    }
}

impl OpsRuntime {
    #[op(
        name = "ingest_session",
        category = "session",
        description = "Ingest a full session transcript into memories, concepts, links, and an episode using the full extraction pipeline. Accepts `content` (raw text) or `turns` (structured role/content list).",
        mutating = true,
        mcp(name = "rein_ingest_session"),
        rest(method = "POST", path = "/api/ingest_session"),
        auth = "mutation_marker"
    )]
    pub async fn ingest_session(
        &self,
        params: IngestSessionInput,
    ) -> ReinResult<IngestSessionOutput> {
        let agent_label = params.agent_label.clone();
        // Who is calling, as this server knows it. The `agent_label`
        // parameter is only a claim and is recorded as one
        // (`ops::ingest_contributors`).
        let caller = self.caller_provenance();
        let is_subagent = params.is_subagent.unwrap_or(false);
        let async_mode = params.async_mode.unwrap_or(false);

        let started_at = params
            .started_at
            .as_deref()
            .and_then(parse_datetime)
            .or_else(|| params.started_at.as_deref().and_then(parse_datetime_end));
        let source_label = Some(self.surface_source_label().to_string());
        // An empty `turns` list next to `content` does not override it.
        let turns = match (params.turns, &params.content) {
            (Some(turns), Some(_)) if turns.is_empty() => None,
            (turns, _) => turns,
        };
        let session_turns = match (turns, params.content) {
            (Some(turns), _) => {
                let total_chars: usize = turns.iter().map(|t| t.role.len() + t.content.len()).sum();
                if total_chars > INGEST_SESSION_MAX_CHARS {
                    return Err(ReinError::Config(format!(
                        "turns too large (max {} bytes aggregate)",
                        INGEST_SESSION_MAX_CHARS
                    ))
                    .with_kind(crate::types::OpsErrorKind::BadRequest));
                }
                if turns.len() > INGEST_SESSION_MAX_TURNS {
                    return Err(ReinError::Config(format!(
                        "too many turns (max {})",
                        INGEST_SESSION_MAX_TURNS
                    ))
                    .with_kind(crate::types::OpsErrorKind::BadRequest));
                }
                turns
                    .into_iter()
                    .map(|t| SessionTurn {
                        role: t.role,
                        content: t.content,
                    })
                    .collect::<Vec<_>>()
            }
            (None, Some(content)) => {
                if content.len() > INGEST_SESSION_MAX_CHARS {
                    return Err(ReinError::Config(format!(
                        "content too large (max {} bytes)",
                        INGEST_SESSION_MAX_CHARS
                    ))
                    .with_kind(crate::types::OpsErrorKind::BadRequest));
                }
                // Blank text has nothing to extract (matches the plain-text
                // ingest path).
                if !async_mode && content.trim().is_empty() {
                    return Ok(IngestReport::default().into());
                }
                let content = if async_mode {
                    content
                } else {
                    content.trim().to_string()
                };
                vec![SessionTurn {
                    role: "session".to_string(),
                    content,
                }]
            }
            (None, None) => {
                return Err(ReinError::Config(
                    "ingest_session requires either `content` or `turns`".to_string(),
                )
                .with_kind(crate::types::OpsErrorKind::BadRequest));
            }
        };
        let session = SessionIngest {
            schema_version: 1,
            artifact_kind: "session".to_string(),
            session_id: params.session_id,
            title: params.title,
            started_at,
            ended_at: None,
            summary: params.summary,
            source_agent: agent_label.clone(),
            source_label,
            compact_summary: params.compact_summary,
            tool_outputs: params.tool_outputs.unwrap_or_default(),
            turns: session_turns,
        };
        let cfg = self.config.as_ref().clone();
        let report = if async_mode {
            crate::ops::queue_ingest_session(
                &cfg,
                &session,
                agent_label.as_deref(),
                is_subagent,
                crate::ops::IngestSource::Caller(caller),
            )?
        } else {
            crate::ops::ingest_session_report(
                &cfg,
                &session,
                agent_label.as_deref(),
                is_subagent,
                &caller,
            )
            .await?
        };

        Ok(report.into())
    }

    /// Tag artifacts with the surface they came through. Pre-migration the
    /// MCP handler hardcoded "mcp"; REST callers should be distinguishable
    /// because the raw artifact metadata is used later for dedup/audit.
    fn surface_source_label(&self) -> &'static str {
        match self.surface() {
            crate::ops::SurfaceKind::Mcp => "mcp",
            crate::ops::SurfaceKind::Rest => "rest",
            crate::ops::SurfaceKind::Cli => "cli",
        }
    }
}

fn parse_datetime(s: &str) -> Option<chrono::DateTime<chrono::Utc>> {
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

fn parse_datetime_end(s: &str) -> Option<chrono::DateTime<chrono::Utc>> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    const TRANSCRIPT: &str = "User: We decided to switch the billing database to PostgreSQL \
         because SQLite was locking under concurrent load.\nAssistant: We will keep the \
         migration plan in the project memory.";

    /// An offline config (rule-based extraction) over a tempdir database.
    fn offline_config() -> (Arc<crate::config::ReinConfig>, tempfile::TempDir) {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let mut config = crate::config::ReinConfig::load_from_str(
            "[extract]\nprovider = \"none\"\n\n[sync]\nsupermemory_enabled = false\n\
             auto_memory_enabled = false\n",
        )
        .expect("config");
        config.database.path = tmp
            .path()
            .join("memories.db")
            .to_string_lossy()
            .into_owned();
        config.hooks.buffer_dir = tmp.path().join("buffer").to_string_lossy().into_owned();
        (Arc::new(config), tmp)
    }

    /// Run the real op synchronously (no queue, no worker).
    fn ingest(runtime: &OpsRuntime, agent_label: Option<&str>) -> IngestSessionOutput {
        let params: IngestSessionInput = serde_json::from_value(serde_json::json!({
            "content": TRANSCRIPT,
            "agent_label": agent_label,
        }))
        .expect("params");
        let out = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("tokio runtime")
            .block_on(runtime.ingest_session(params))
            .expect("ingest");
        assert!(!out.queued);
        assert!(out.memory_count >= 1, "the transcript yields a memory");
        out
    }

    /// Every `(agent, project, origin)` in the table, sorted and deduplicated.
    fn all_contributors(config: &crate::config::ReinConfig) -> Vec<(String, String, String)> {
        let store = config.open_store().expect("open store");
        let mut stmt = store
            .conn()
            .prepare(
                "SELECT DISTINCT agent, project, origin FROM memory_provenance ORDER BY 1, 2, 3",
            )
            .unwrap();
        let rows = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .unwrap();
        rows.map(|r| r.unwrap()).collect()
    }

    fn triple(agent: &str, project: &str, origin: &str) -> (String, String, String) {
        (agent.to_string(), project.to_string(), origin.to_string())
    }

    #[test]
    fn ingest_records_the_client_and_marks_the_label_parameter_as_claimed() {
        let (config, _tmp) = offline_config();
        let runtime = OpsRuntime::for_mcp(config.clone())
            .with_client_label(Some("claude-desktop".to_string()))
            .with_project_from_cwd(false);
        let out = ingest(&runtime, Some("codex"));

        let store = config.open_store().unwrap();
        for id in &out.stored_memory_ids {
            let mut rows: Vec<(String, String, String)> = store
                .provenance_for(id)
                .unwrap()
                .into_iter()
                .map(|row| (row.agent, row.project, row.origin))
                .collect();
            rows.sort();
            assert_eq!(
                rows,
                vec![
                    triple("claude-desktop", "", "client"),
                    triple("codex", "", "claimed")
                ]
            );
            // The search keyword still carries the label parameter.
            let keywords = crate::types::MemoryStore::get(&store, id).unwrap().keywords;
            assert!(keywords.iter().any(|k| k == "agent:codex"));
        }
        // Nothing in the table says rein established the label itself.
        assert_eq!(
            all_contributors(&config),
            vec![
                triple("claude-desktop", "", "client"),
                triple("codex", "", "claimed")
            ]
        );
        // The session artifact keeps the label as before.
        let source_agent: Option<String> = store
            .conn()
            .query_row("SELECT source_agent FROM session_artifacts", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(source_agent.as_deref(), Some("codex"));
    }

    #[test]
    fn ingest_without_any_label_over_http_records_nobody() {
        let (config, _tmp) = offline_config();
        let runtime = OpsRuntime::for_rest(config.clone());
        let out = ingest(&runtime, None);

        assert_eq!(all_contributors(&config), Vec::new());
        // The fallback label is still the search keyword, as before.
        let store = config.open_store().unwrap();
        let keywords = crate::types::MemoryStore::get(&store, &out.stored_memory_ids[0])
            .unwrap()
            .keywords;
        assert!(keywords.iter().any(|k| k == "agent:manual-ingest"));
    }

    #[test]
    fn ingest_with_only_a_label_parameter_records_it_as_claimed() {
        let (config, _tmp) = offline_config();
        let runtime = OpsRuntime::for_rest(config.clone());
        ingest(&runtime, Some("Codex@run7"));
        assert_eq!(
            all_contributors(&config),
            vec![triple("codex", "", "claimed")]
        );
    }

    #[test]
    fn content_ingest_keeps_session_metadata_and_ignores_empty_turns() {
        let (config, _tmp) = offline_config();
        let runtime = OpsRuntime::for_rest(config.clone());
        let params: IngestSessionInput = serde_json::from_value(serde_json::json!({
            "content": TRANSCRIPT,
            "turns": [],
            "title": "Billing DB decision",
            "session_id": "sess-42",
            "summary": "Chose PostgreSQL",
        }))
        .expect("params");
        let out = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("tokio runtime")
            .block_on(runtime.ingest_session(params))
            .expect("ingest");
        assert!(out.memory_count >= 1, "content must not be discarded");
        let store = config.open_store().unwrap();
        let row: (
            Option<String>,
            Option<String>,
            Option<String>,
            Option<String>,
        ) = store
            .conn()
            .query_row(
                "SELECT title, session_id, summary, source_label FROM session_artifacts",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .unwrap();
        assert_eq!(row.0.as_deref(), Some("Billing DB decision"));
        assert_eq!(row.1.as_deref(), Some("sess-42"));
        assert_eq!(row.2.as_deref(), Some("Chose PostgreSQL"));
        assert_eq!(row.3.as_deref(), Some("rest"));
    }
}
