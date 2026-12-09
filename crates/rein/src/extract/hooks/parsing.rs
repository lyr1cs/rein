//! Payload parsing for Claude Code and Codex hook JSON formats.

use regex::Regex;
use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::sync::OnceLock;

/// Hard cap on hook transcript files loaded via `transcript_path`.
///
/// Hook payloads are untrusted input, so never follow an arbitrary path into an
/// unbounded `read_to_string`. 16 MiB is far above real transcript sizes while
/// still preventing accidental or malicious large-file ingestion.
const MAX_HOOK_TRANSCRIPT_BYTES: u64 = 16 * 1024 * 1024;

/// Check if a line likely contains secrets
pub fn looks_like_secret(line: &str) -> bool {
    let lower = line.to_lowercase();
    let patterns = [
        "api_key=",
        "api-key=",
        "apikey=",
        "token=",
        "access_token=",
        "client_secret=",
        "secret=",
        "password=",
        "authorization:",
        "bearer ",
        "export gemini_api_key",
        "export supermemory",
        "export rein_http_token",
        "export openai_api_key",
        "sk-",
        "gho_",
        "ghp_",
        "sm_",
        "-----begin",
        "-----end",
    ];
    patterns.iter().any(|p| lower.contains(p))
        || secret_redactors().iter().any(|pair| pair.0.is_match(line))
}

/// Redact obvious secrets from free-form text before persistence or display.
pub fn redact_secrets(text: &str) -> String {
    let mut redacted = text.to_string();
    for (re, replacement) in secret_redactors().iter() {
        redacted = re.replace_all(&redacted, *replacement).into_owned();
    }
    redacted
}

fn secret_redactors() -> &'static Vec<(Regex, &'static str)> {
    static REDACTORS: OnceLock<Vec<(Regex, &'static str)>> = OnceLock::new();
    REDACTORS.get_or_init(|| {
        vec![
            (
                Regex::new(r"(?is)-----BEGIN [^-]+-----.*?-----END [^-]+-----").unwrap(),
                "[REDACTED_PEM_BLOCK]",
            ),
            (
                Regex::new(r"(?i)\b(authorization\s*:\s*bearer)\s+[^\s]+").unwrap(),
                "$1 [REDACTED]",
            ),
            (
                Regex::new(r#"(?i)(["'](?:api[_-]?key|access[_-]?token|client[_-]?secret|token|secret|password)["']\s*:\s*")([^"]*)(")"#).unwrap(),
                "$1[REDACTED]$3",
            ),
            (
                Regex::new(r#"(?i)(["'](?:api[_-]?key|access[_-]?token|client[_-]?secret|token|secret|password)["']\s*:\s*')([^']*)(')"#).unwrap(),
                "$1[REDACTED]$3",
            ),
            (
                Regex::new(r#"(?i)\b((?:api[_-]?key|access[_-]?token|client[_-]?secret|token|secret|password)\s*[:=]\s*)("[^"]*"|'[^']*'|[^\s]+)"#).unwrap(),
                "$1[REDACTED]",
            ),
            (
                Regex::new(r"(?i)\b(export\s+(?:gemini_api_key|supermemory_cc_api_key|rein_http_token|openai_api_key)\s*=\s*)[^\s]+").unwrap(),
                "$1[REDACTED]",
            ),
            (Regex::new(r"\bsk-[A-Za-z0-9_-]{20,}\b").unwrap(), "[REDACTED_API_KEY]"),
            (
                Regex::new(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b").unwrap(),
                "[REDACTED_GITHUB_TOKEN]",
            ),
            (
                Regex::new(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b").unwrap(),
                "[REDACTED_GITHUB_TOKEN]",
            ),
            (Regex::new(r"\bhf_[A-Za-z]{20,}\b").unwrap(), "[REDACTED_HF_TOKEN]"),
            (Regex::new(r"\bAKIA[0-9A-Z]{16}\b").unwrap(), "[REDACTED_AWS_KEY]"),
            (Regex::new(r"\bAIza[0-9A-Za-z\-_]{20,}\b").unwrap(), "[REDACTED_GCP_KEY]"),
            (
                Regex::new(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b").unwrap(),
                "[REDACTED_SLACK_TOKEN]",
            ),
            (Regex::new(r"\bsm_[A-Za-z0-9_-]{20,}\b").unwrap(), "[REDACTED_SM_TOKEN]"),
        ]
    })
}

/// Returns the subagent identifier if the hook fired inside a subagent.
pub fn hook_agent_id(input: &str) -> Option<String> {
    serde_json::from_str::<serde_json::Value>(input)
        .ok()
        .and_then(|json| {
            json.get("agent_id")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
        })
}

pub fn hook_agent_type(input: &str) -> Option<String> {
    serde_json::from_str::<serde_json::Value>(input)
        .ok()
        .and_then(|json| {
            json.get("agent_type")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
        })
}

pub fn is_subagent_hook(input: &str) -> bool {
    hook_agent_id(input).is_some()
}

/// Best-effort runtime client/agent label.
/// Prefer explicit override, then detect common agent environments.
/// Whether the calling hook runtime is Codex. Precedence (codex round-20
/// P2): an explicit `REIN_AGENT_LABEL` decides outright (`codex`,
/// `codex-main`, `codex:ci` … are Codex, anything else is not); otherwise
/// Claude Code's own markers (`CLAUDECODE`, `CLAUDE_CODE_ENTRYPOINT`) win
/// over Codex variables, which a Claude hook can inherit from a
/// Codex-managed shell; only then do `CODEX_THREAD_ID` / `CODEX_CI` count.
/// A Codex hook launched from inside a Claude Code shell should set
/// `REIN_AGENT_LABEL=codex`.
pub fn hook_runtime_is_codex() -> bool {
    classify_hook_runtime(
        std::env::var("REIN_AGENT_LABEL").ok().as_deref(),
        claude_runtime_markers_present(),
        codex_runtime_markers_present(),
    )
}

/// Pure form of [`hook_runtime_is_codex`]; returns `true` for Codex.
pub(crate) fn classify_hook_runtime(
    explicit_label: Option<&str>,
    claude_markers: bool,
    codex_markers: bool,
) -> bool {
    if let Some(label) = explicit_label
        .map(str::trim)
        .filter(|label| !label.is_empty())
    {
        return runtime_label_is_codex(label);
    }
    if claude_markers {
        return false;
    }
    codex_markers
}

fn claude_runtime_markers_present() -> bool {
    std::env::var("CLAUDECODE").is_ok() || std::env::var("CLAUDE_CODE_ENTRYPOINT").is_ok()
}

fn codex_runtime_markers_present() -> bool {
    std::env::var("CODEX_THREAD_ID").is_ok() || std::env::var("CODEX_CI").is_ok()
}

/// `codex` exactly, or `codex` followed by a separator (`codex-main`,
/// `codex:ci`, `codex_2`). `codexplorer` is not Codex.
pub fn runtime_label_is_codex(label: &str) -> bool {
    let lower = label.trim().to_ascii_lowercase();
    match lower.strip_prefix("codex") {
        Some("") => true,
        Some(rest) => rest.chars().next().is_some_and(|c| !c.is_alphanumeric()),
        None => false,
    }
}

const MAX_AGENT_LABEL_CHARS: usize = 64;

/// Reduce a free-form client name to an agent label: lowercase, whitespace
/// runs become `-`, only `[a-z0-9._-]` is kept, at most 64 characters,
/// no `-` at either end. `None` when nothing is left. `:` and `@` are
/// dropped so a client cannot name itself like a hook subagent label
/// (`codex:default@<run>`).
pub fn normalize_agent_label(raw: &str) -> Option<String> {
    let label: String = raw
        .split_whitespace()
        .collect::<Vec<_>>()
        .join("-")
        .to_lowercase()
        .chars()
        .filter(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '-'))
        .take(MAX_AGENT_LABEL_CHARS)
        .collect();
    // A dash left at either end stood next to characters that were dropped.
    let label = label.trim_matches('-');
    if label.is_empty() {
        None
    } else {
        Some(label.to_string())
    }
}

pub fn runtime_agent_label() -> String {
    if let Ok(label) = std::env::var("REIN_AGENT_LABEL") {
        let trimmed = label.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    // Claude's own markers before Codex variables a Claude hook may have
    // inherited from a Codex-managed shell (same precedence as
    // `hook_runtime_is_codex`).
    if claude_runtime_markers_present() {
        return "claude-code".to_string();
    }
    if codex_runtime_markers_present() {
        return "codex".to_string();
    }
    // Grok Build (formerly Cursor) terminal UI sets these for every hook.
    if std::env::var("GROK_SESSION_ID").is_ok() || std::env::var("GROK_HOOK_EVENT").is_ok() {
        return "grok-build".to_string();
    }
    if std::env::var("CURSOR_TRACE_ID").is_ok() || std::env::var("CURSOR_AGENT").is_ok() {
        return "cursor".to_string();
    }
    if std::env::var("WINDSURF").is_ok() || std::env::var("CODEIUM").is_ok() {
        return "windsurf".to_string();
    }
    if std::env::var("GEMINI_CLI").is_ok() {
        return "gemini".to_string();
    }
    if std::env::var("OPENCODE").is_ok() {
        return "opencode".to_string();
    }
    "unknown-agent".to_string()
}

pub fn classify_hook_agent(input: &str) -> (String, bool) {
    let runtime = runtime_agent_label();
    let agent_id = hook_agent_id(input);
    let agent_type = hook_agent_type(input);
    if let Some(agent_id) = agent_id {
        let short_id: String = agent_id.chars().take(8).collect();
        let label = agent_type
            .filter(|t| !t.trim().is_empty())
            .map(|t| format!("{runtime}:{t}@{short_id}"))
            .unwrap_or_else(|| format!("{runtime}:subagent@{short_id}"));
        tracing::debug!("subagent hook detected: agent_id={agent_id}, label={label}");
        (label, true)
    } else {
        (runtime, false)
    }
}

/// Extract text content from a Claude Code hook JSON payload.
/// Falls back to raw input if not valid JSON.
pub fn extract_hook_text(input: &str) -> String {
    if let Ok(json) = serde_json::from_str::<serde_json::Value>(input) {
        if let Some(output) = json.get("tool_output").and_then(|v| v.as_str()) {
            return output.to_string();
        }
        if let Some(text) = extract_codex_hook_text(&json, false) {
            return text;
        }
        if let Some(path) = json.get("transcript_path").and_then(|v| v.as_str()) {
            if let Some(reader) = open_transcript_reader(path, "extract_hook_text") {
                return extract_transcript_text(reader);
            }
        }
        if let Some(transcript) = json.get("transcript").and_then(|v| v.as_str()) {
            return transcript.to_string();
        }
        if let Some(summary) = json.get("summary").and_then(|v| v.as_str()) {
            return summary.to_string();
        }
        return String::new();
    }
    input.to_string()
}

/// Like extract_hook_text but with larger limits for LLM consumption.
pub fn extract_hook_text_for_llm(input: &str) -> String {
    if let Ok(json) = serde_json::from_str::<serde_json::Value>(input) {
        if let Some(output) = json.get("tool_output").and_then(|v| v.as_str()) {
            return output.to_string();
        }
        if let Some(text) = extract_codex_hook_text(&json, true) {
            return text;
        }
        if let Some(path) = json.get("transcript_path").and_then(|v| v.as_str()) {
            if let Some(reader) = open_transcript_reader(path, "extract_hook_text_for_llm") {
                return extract_transcript_text_for_llm(reader);
            }
        }
        if let Some(transcript) = json.get("transcript").and_then(|v| v.as_str()) {
            return transcript.to_string();
        }
        if let Some(summary) = json.get("summary").and_then(|v| v.as_str()) {
            return summary.to_string();
        }
        return String::new();
    }
    input.to_string()
}

fn extract_codex_hook_text(json: &serde_json::Value, prefer_transcript: bool) -> Option<String> {
    let event = json.get("hook_event_name").and_then(|v| v.as_str())?;
    match event {
        "PreToolUse" | "PermissionRequest" | "PostToolUse" => codex_tool_hook_text(json, event),
        "UserPromptSubmit" => non_empty_json_str(json, "prompt").map(str::to_string),
        "Stop" => {
            if prefer_transcript {
                if let Some(text) = transcript_text_from_json(json, true) {
                    return Some(text);
                }
            }
            non_empty_json_str(json, "last_assistant_message")
                .or_else(|| non_empty_json_str(json, "summary"))
                .map(str::to_string)
        }
        "SessionStart" => None,
        _ => None,
    }
}

fn codex_tool_hook_text(json: &serde_json::Value, event: &str) -> Option<String> {
    let mut parts = vec![format!("Codex {event}")];

    if let Some(tool_name) = non_empty_json_str(json, "tool_name") {
        parts.push(format!("Tool: {tool_name}"));
    }

    if let Some(input) = json.get("tool_input") {
        let text = json_value_to_text(input);
        if !text.trim().is_empty() {
            parts.push(format!("Input:\n{text}"));
        }
    }

    if let Some(response) = json.get("tool_response") {
        let text = json_value_to_text(response);
        if !text.trim().is_empty() {
            parts.push(format!("Output:\n{text}"));
        }
    }

    if parts.len() == 1 {
        return None;
    }
    Some(redact_secrets(&parts.join("\n\n")))
}

fn transcript_text_from_json(json: &serde_json::Value, for_llm: bool) -> Option<String> {
    let path = json.get("transcript_path").and_then(|v| v.as_str())?;
    let reader = open_transcript_reader(
        path,
        if for_llm {
            "extract_codex_hook_text_for_llm"
        } else {
            "extract_codex_hook_text"
        },
    )?;
    let text = if for_llm {
        extract_transcript_text_for_llm(reader)
    } else {
        extract_transcript_text(reader)
    };
    if text.trim().is_empty() {
        None
    } else {
        Some(text)
    }
}

fn non_empty_json_str<'a>(json: &'a serde_json::Value, key: &str) -> Option<&'a str> {
    json.get(key).and_then(|v| v.as_str()).and_then(|s| {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed)
        }
    })
}

fn json_value_to_text(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::Null => String::new(),
        serde_json::Value::Bool(_) | serde_json::Value::Number(_) => value.to_string(),
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(items) => items
            .iter()
            .map(json_value_to_text)
            .filter(|s| !s.trim().is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        serde_json::Value::Object(map) => {
            let preferred = [
                "command",
                "stdout",
                "stderr",
                "aggregated_output",
                "output",
                "content",
                "text",
                "message",
                "error",
                "exit_code",
            ];
            let mut parts = Vec::new();
            for key in preferred {
                if let Some(v) = map.get(key) {
                    let text = json_value_to_text(v);
                    if !text.trim().is_empty() {
                        parts.push(format!("{key}: {text}"));
                    }
                }
            }
            if parts.is_empty() {
                serde_json::to_string(value).unwrap_or_default()
            } else {
                parts.join("\n")
            }
        }
    }
}

fn open_transcript_reader(path: &str, context: &str) -> Option<BufReader<std::fs::File>> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return None;
    }

    let transcript_path = std::path::Path::new(trimmed);
    let has_jsonl_ext = transcript_path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| matches!(ext.to_ascii_lowercase().as_str(), "jsonl" | "ndjson"))
        .unwrap_or(false);
    if !has_jsonl_ext {
        tracing::warn!(
            context = context,
            path = %trimmed,
            "hook transcript_path rejected: expected .jsonl/.ndjson file"
        );
        return None;
    }

    let metadata = match std::fs::symlink_metadata(transcript_path) {
        Ok(metadata) => metadata,
        Err(error) => {
            tracing::warn!(
                context = context,
                path = %trimmed,
                error = %error,
                "hook transcript_path unreadable"
            );
            return None;
        }
    };
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        tracing::warn!(
            context = context,
            path = %trimmed,
            "hook transcript_path rejected: not a regular file"
        );
        return None;
    }
    if metadata.len() > MAX_HOOK_TRANSCRIPT_BYTES {
        tracing::warn!(
            context = context,
            path = %trimmed,
            size = metadata.len(),
            cap = MAX_HOOK_TRANSCRIPT_BYTES,
            "hook transcript_path rejected: file exceeds size cap"
        );
        return None;
    }

    match std::fs::File::open(transcript_path) {
        Ok(file) => Some(BufReader::new(file)),
        Err(error) => {
            tracing::warn!(
                context = context,
                path = %trimmed,
                error = %error,
                "hook transcript_path open failed"
            );
            None
        }
    }
}

fn extract_transcript_turn(entry: &serde_json::Value) -> Option<(&'static str, String)> {
    let msg_type = entry.get("type").and_then(|v| v.as_str()).unwrap_or("");
    // v1.2 audit F1 (High): Claude Code transcript JSONL emits `"user"` for
    // user turns (verified against live transcripts: hundreds of "user"
    // entries, zero "human") — the old "human"-only match silently dropped
    // EVERY user turn from session ingest, turn counting, and stop-time
    // extraction, so user-stated facts/preferences/decisions never reached
    // the extractor. "human" is kept for older transcript formats. Tool
    // results also arrive as `"user"` entries, but their content blocks are
    // `tool_result` (not `text`), so `extract_message_content` already
    // returns empty for them and they stay excluded.
    if msg_type != "human" && msg_type != "user" && msg_type != "assistant" {
        return None;
    }
    let content = if let Some(msg) = entry.get("message") {
        extract_message_content(msg.get("content"))
    } else {
        extract_message_content(entry.get("content"))
    };
    if content.is_empty() {
        return None;
    }
    let role = if msg_type == "assistant" {
        "Assistant"
    } else {
        "User"
    };
    Some((role, content))
}

fn extract_transcript_text_with_limits<R: BufRead>(
    reader: R,
    max_turns: usize,
    max_chars_per_turn: usize,
) -> String {
    if max_turns == 0 {
        return String::new();
    }

    let mut turns = VecDeque::with_capacity(max_turns.min(64));
    for line in reader.lines() {
        let Ok(line) = line else {
            continue;
        };
        let Ok(entry) = serde_json::from_str::<serde_json::Value>(&line) else {
            continue;
        };
        if let Some((role, content)) = extract_transcript_turn(&entry) {
            let truncated: String = content.chars().take(max_chars_per_turn).collect();
            if turns.len() == max_turns {
                turns.pop_front();
            }
            turns.push_back(format!("{role}: {truncated}"));
        }
    }
    turns.into_iter().collect::<Vec<_>>().join("\n\n")
}

fn extract_transcript_text<R: BufRead>(reader: R) -> String {
    extract_transcript_text_with_limits(reader, 20, 500)
}

fn extract_transcript_text_for_llm<R: BufRead>(reader: R) -> String {
    extract_transcript_text_with_limits(reader, 200, 4000)
}

fn extract_message_content(content: Option<&serde_json::Value>) -> String {
    match content {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .filter_map(|item| {
                if let Some(s) = item.as_str() {
                    Some(s.to_string())
                } else if item.get("type").and_then(|t| t.as_str()) == Some("text") {
                    item.get("text")
                        .and_then(|t| t.as_str())
                        .map(|s| s.to_string())
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join(" "),
        _ => String::new(),
    }
}

/// Count actual conversation turns from a hook payload.
pub fn count_transcript_turns(input: &str) -> usize {
    if let Ok(json) = serde_json::from_str::<serde_json::Value>(input) {
        if let Some(path) = json.get("transcript_path").and_then(|v| v.as_str()) {
            if let Some(reader) = open_transcript_reader(path, "count_transcript_turns") {
                return reader
                    .lines()
                    .map_while(Result::ok)
                    .filter_map(|line| serde_json::from_str::<serde_json::Value>(&line).ok())
                    .filter(|entry| extract_transcript_turn(entry).is_some())
                    .count();
            }
        }
    }
    0
}

/// Parse a hook payload into a structured SessionIngest when possible.
pub fn extract_hook_session_ingest(input: &str) -> Option<crate::types::SessionIngest> {
    let json = serde_json::from_str::<serde_json::Value>(input).ok()?;
    let summary = json
        .get("summary")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    if let Some(path) = json.get("transcript_path").and_then(|v| v.as_str()) {
        let reader = open_transcript_reader(path, "extract_hook_session_ingest")?;
        // Keep the NEWEST turns within the budget. Stopping at the first 500
        // turns / 500 KB read from the top meant every later Stop firing on a
        // long session re-submitted the same oldest prefix and the newest
        // decisions never reached extraction.
        let mut turns = std::collections::VecDeque::new();
        const MAX_HOOK_TURNS: usize = 500;
        const MAX_HOOK_CHARS: usize = 500_000;
        let mut total_chars = 0usize;
        for line in reader.lines() {
            let Ok(line) = line else {
                continue;
            };
            let Ok(entry) = serde_json::from_str::<serde_json::Value>(&line) else {
                continue;
            };
            let Some((role, content)) = extract_transcript_turn(&entry) else {
                continue;
            };
            total_chars += content.len();
            turns.push_back(crate::types::SessionTurn {
                role: role.to_string(),
                content,
            });
            while turns.len() > 1 && (turns.len() > MAX_HOOK_TURNS || total_chars > MAX_HOOK_CHARS)
            {
                if let Some(oldest) = turns.pop_front() {
                    total_chars = total_chars.saturating_sub(oldest.content.len());
                }
            }
        }
        return Some(crate::types::SessionIngest {
            schema_version: 1,
            artifact_kind: "session".to_string(),
            session_id: Some(path.to_string()),
            title: None,
            started_at: None,
            ended_at: None,
            summary,
            source_agent: Some(runtime_agent_label()),
            source_label: Some("hook_stop".to_string()),
            compact_summary: None,
            tool_outputs: vec![],
            turns: turns.into_iter().collect(),
        });
    }

    if let Some(transcript) = json.get("transcript").and_then(|v| v.as_str()) {
        return Some(crate::types::SessionIngest {
            schema_version: 1,
            artifact_kind: "session".to_string(),
            session_id: None,
            title: None,
            started_at: None,
            ended_at: None,
            summary,
            source_agent: Some(runtime_agent_label()),
            source_label: Some("hook_stop".to_string()),
            compact_summary: None,
            tool_outputs: vec![],
            turns: vec![crate::types::SessionTurn {
                role: "Transcript".to_string(),
                content: transcript.to_string(),
            }],
        });
    }

    None
}

#[cfg(test)]
mod tests {
    use super::{
        count_transcript_turns, extract_hook_session_ingest, extract_hook_text,
        extract_hook_text_for_llm, looks_like_secret, redact_secrets, MAX_HOOK_TRANSCRIPT_BYTES,
    };
    use std::io::Write;
    use tempfile::tempdir;

    #[test]
    fn normalize_agent_label_cleans_client_names() {
        use super::normalize_agent_label;
        assert_eq!(
            normalize_agent_label("Claude Desktop").as_deref(),
            Some("claude-desktop")
        );
        assert_eq!(
            normalize_agent_label("  claude-code ").as_deref(),
            Some("claude-code")
        );
        // A client cannot name itself like a hook subagent label.
        assert_eq!(
            normalize_agent_label("codex:default@019f").as_deref(),
            Some("codexdefault019f")
        );
        assert_eq!(normalize_agent_label(":@"), None);
        assert_eq!(
            normalize_agent_label("weird/name!").as_deref(),
            Some("weirdname")
        );
        assert_eq!(normalize_agent_label("   "), None);
    }

    #[test]
    fn normalize_agent_label_collapses_whitespace_and_caps_length() {
        use super::normalize_agent_label;
        assert_eq!(
            normalize_agent_label("My \t\n Client  v2").as_deref(),
            Some("my-client-v2")
        );
        assert_eq!(normalize_agent_label("客户端 !/"), None);
        assert_eq!(normalize_agent_label("Éditeur").as_deref(), Some("diteur"));
        let long = normalize_agent_label(&"Ab".repeat(100)).unwrap();
        assert_eq!(long, "ab".repeat(32));
    }

    #[test]
    fn redact_masks_assignment_and_bearer_values() {
        let input = "authorization: Bearer sk-secret-12345678901234567890\nOPENAI_API_KEY=sk-proj-abcdefghijklmnopqrstuvwxyz1234567890";
        let output = redact_secrets(input);
        assert!(!output.contains("sk-secret-12345678901234567890"));
        assert!(!output.contains("sk-proj-abcdefghijklmnopqrstuvwxyz1234567890"));
        assert!(output.contains("[REDACTED]") || output.contains("[REDACTED_API_KEY]"));
    }

    #[test]
    fn secret_detection_catches_known_token_formats() {
        assert!(looks_like_secret(
            "Authorization: Bearer sk-abcdefghijklmnopqrstuvwx1234567890"
        ));
        assert!(looks_like_secret(
            "github_pat_abcdefghijklmnopqrstuvwxyz0123456789"
        ));
        assert!(!looks_like_secret(
            "We chose PostgreSQL for the billing database."
        ));
    }

    #[test]
    fn redact_masks_json_quoted_secret_keys() {
        let input = r#"{"token":"plain-secret","access_token":"rot-secret","client_secret":"shh"}"#;
        let output = redact_secrets(input);
        assert!(!output.contains("plain-secret"));
        assert!(!output.contains("rot-secret"));
        assert!(!output.contains("shh"));
        assert!(output.contains(r#""token":"[REDACTED]""#));
        assert!(output.contains(r#""access_token":"[REDACTED]""#));
        assert!(output.contains(r#""client_secret":"[REDACTED]""#));
    }

    #[test]
    fn transcript_path_rejects_non_jsonl_files_and_falls_back() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("transcript.txt");
        let mut file = std::fs::File::create(&path).unwrap();
        writeln!(
            file,
            r#"{{"type":"assistant","message":{{"content":"secret transcript"}}}}"#
        )
        .unwrap();

        let payload = serde_json::json!({
            "transcript_path": path,
            "summary": "fallback summary",
            "transcript": "fallback transcript"
        })
        .to_string();

        assert_eq!(extract_hook_text(&payload), "fallback transcript");
        assert_eq!(extract_hook_text_for_llm(&payload), "fallback transcript");
        assert_eq!(count_transcript_turns(&payload), 0);
        assert!(extract_hook_session_ingest(&payload).is_none());
    }

    #[test]
    fn transcript_path_rejects_oversize_files_and_falls_back() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("transcript.jsonl");
        let file = std::fs::File::create(&path).unwrap();
        file.set_len(MAX_HOOK_TRANSCRIPT_BYTES + 1).unwrap();

        let payload = serde_json::json!({
            "transcript_path": path,
            "summary": "fallback summary",
        })
        .to_string();

        assert_eq!(extract_hook_text(&payload), "fallback summary");
        assert_eq!(extract_hook_text_for_llm(&payload), "fallback summary");
        assert_eq!(count_transcript_turns(&payload), 0);
        assert!(extract_hook_session_ingest(&payload).is_none());
    }

    #[test]
    fn codex_post_tool_use_prefers_tool_response_over_transcript() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("transcript.jsonl");
        let mut file = std::fs::File::create(&path).unwrap();
        writeln!(
            file,
            r#"{{"type":"assistant","message":{{"content":"old transcript"}}}}"#
        )
        .unwrap();

        let payload = serde_json::json!({
            "hook_event_name": "PostToolUse",
            "session_id": "codex-session",
            "turn_id": "codex-turn",
            "cwd": "/tmp/project",
            "model": "gpt-5.5",
            "tool_name": "Bash",
            "tool_input": { "command": "cargo test -p rein parsing" },
            "tool_response": {
                "stdout": "test result: ok",
                "stderr": "warning: one warning",
                "exit_code": 0
            },
            "transcript_path": path
        })
        .to_string();

        let text = extract_hook_text(&payload);
        assert!(text.contains("PostToolUse"));
        assert!(text.contains("Bash"));
        assert!(text.contains("cargo test -p rein parsing"));
        assert!(text.contains("test result: ok"));
        assert!(text.contains("warning: one warning"));
        assert!(!text.contains("old transcript"));
    }

    /// v1.2 audit F1 (High): real Claude Code transcripts use `"user"` (not
    /// `"human"`) for user turns. Both must parse; tool_result-only user
    /// entries must stay excluded; legacy `"human"` keeps working.
    #[test]
    fn long_transcripts_keep_the_newest_turns() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("long.jsonl");
        let mut file = std::fs::File::create(&path).unwrap();
        for i in 0..650 {
            writeln!(
                file,
                r#"{{"type":"user","message":{{"content":[{{"type":"text","text":"turn {i}"}}]}}}}"#
            )
            .unwrap();
        }
        writeln!(
            file,
            r#"{{"type":"user","message":{{"content":[{{"type":"text","text":"final decision: ship on Friday"}}]}}}}"#
        )
        .unwrap();
        let payload = serde_json::json!({ "transcript_path": path }).to_string();
        let session = extract_hook_session_ingest(&payload).expect("session");
        assert_eq!(session.turns.len(), 500);
        assert_eq!(
            session.turns.last().map(|t| t.content.as_str()),
            Some("final decision: ship on Friday")
        );
        assert_eq!(session.turns[0].content, "turn 151");
    }

    #[test]
    fn transcript_turns_accept_user_and_human_types() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("transcript.jsonl");
        let mut file = std::fs::File::create(&path).unwrap();
        // Modern Claude Code shape: type "user", content array of text blocks.
        writeln!(
            file,
            r#"{{"type":"user","message":{{"content":[{{"type":"text","text":"I prefer tabs over spaces"}}]}}}}"#
        )
        .unwrap();
        // Tool result arrives as type "user" but with tool_result blocks only —
        // must NOT become a turn.
        writeln!(
            file,
            r#"{{"type":"user","message":{{"content":[{{"type":"tool_result","content":"raw tool output"}}]}}}}"#
        )
        .unwrap();
        writeln!(
            file,
            r#"{{"type":"assistant","message":{{"content":[{{"type":"text","text":"Noted, tabs it is"}}]}}}}"#
        )
        .unwrap();
        // Legacy shape: type "human".
        writeln!(
            file,
            r#"{{"type":"human","message":{{"content":"legacy human turn"}}}}"#
        )
        .unwrap();
        // Non-conversation entry types must stay excluded.
        writeln!(
            file,
            r#"{{"type":"file-history-snapshot","snapshot":{{}}}}"#
        )
        .unwrap();

        let payload = serde_json::json!({ "transcript_path": path }).to_string();
        assert_eq!(
            count_transcript_turns(&payload),
            3,
            "user + assistant + human text turns must count; tool_result and meta entries must not"
        );
        let session = extract_hook_session_ingest(&payload).expect("session ingest");
        let roles: Vec<&str> = session.turns.iter().map(|t| t.role.as_str()).collect();
        assert_eq!(roles, vec!["User", "Assistant", "User"]);
        assert!(session.turns[0].content.contains("I prefer tabs"));
        assert!(
            !session
                .turns
                .iter()
                .any(|t| t.content.contains("raw tool output")),
            "tool_result content must not enter turns"
        );
    }

    #[test]
    fn codex_stop_falls_back_to_last_assistant_message() {
        let payload = serde_json::json!({
            "hook_event_name": "Stop",
            "session_id": "codex-session",
            "turn_id": "codex-turn",
            "cwd": "/tmp/project",
            "model": "gpt-5.5",
            "last_assistant_message": "Implemented the requested hook diagnostics."
        })
        .to_string();

        assert_eq!(
            extract_hook_text_for_llm(&payload),
            "Implemented the requested hook diagnostics."
        );
    }

    #[test]
    fn runtime_label_codex_detection() {
        for yes in [
            "codex",
            "Codex",
            " codex ",
            "codex-main",
            "codex:ci",
            "codex_2",
        ] {
            assert!(super::runtime_label_is_codex(yes), "{yes}");
        }
        for no in [
            "claude-code",
            "codexplorer",
            "",
            "my-codex",
            "unknown-agent",
        ] {
            assert!(!super::runtime_label_is_codex(no), "{no}");
        }
    }

    /// Codex round-20 P2: a Claude Code hook that inherited Codex variables
    /// from a Codex-managed shell is still a Claude hook; an explicit label
    /// beats every marker.
    #[test]
    fn hook_runtime_prefers_explicit_label_then_claude_markers() {
        use super::classify_hook_runtime;
        // Both markers present: Claude wins.
        assert!(!classify_hook_runtime(None, true, true));
        // Only Codex markers: Codex.
        assert!(classify_hook_runtime(None, false, true));
        // No markers at all: not Codex.
        assert!(!classify_hook_runtime(None, false, false));
        // Explicit label decides regardless of markers.
        assert!(classify_hook_runtime(Some("codex"), true, false));
        assert!(classify_hook_runtime(Some(" codex:ci "), true, false));
        assert!(!classify_hook_runtime(Some("claude-code"), false, true));
        // An empty label is no label.
        assert!(!classify_hook_runtime(Some("  "), true, true));
        assert!(classify_hook_runtime(Some(""), false, true));
    }
}
