//! Intelligent memory insertion classifier.
//!
//! Given two memory candidates (an existing one and an incoming one) whose
//! raw lexical similarity falls into a gray zone, ask an LLM to classify
//! the relationship so future store paths can make semantic decisions
//! (Ignore / Update / Merge / CreateNew) instead of mechanical threshold
//! judgments.
//!
//! This POC only produces the verdict and optional synthesized content. It
//! does NOT yet change store_with_dedup behavior — callers are expected to
//! log the verdict for evaluation and continue with the existing mechanical
//! merge path.

use crate::config::{Provider, ReinConfig};
use crate::types::error::{ReinError, ReinResult};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};

/// Lightweight process-wide metrics for observability. Counters only — no
/// histograms or percentiles. Exposed via `metrics_snapshot()`.
pub struct ClassifyMetrics {
    pub attempted: AtomicU64,
    pub success: AtomicU64,
    pub parse_err: AtomicU64,
    pub http_err: AtomicU64,
    pub stale_race: AtomicU64,
}

static METRICS: ClassifyMetrics = ClassifyMetrics {
    attempted: AtomicU64::new(0),
    success: AtomicU64::new(0),
    parse_err: AtomicU64::new(0),
    http_err: AtomicU64::new(0),
    stale_race: AtomicU64::new(0),
};

/// Snapshot the process-wide classifier metrics as (attempted, success, parse_err, http_err, stale_race).
pub fn metrics_snapshot() -> (u64, u64, u64, u64, u64) {
    (
        METRICS.attempted.load(Ordering::Relaxed),
        METRICS.success.load(Ordering::Relaxed),
        METRICS.parse_err.load(Ordering::Relaxed),
        METRICS.http_err.load(Ordering::Relaxed),
        METRICS.stale_race.load(Ordering::Relaxed),
    )
}

/// Called by callers when a pre-flight verdict was discarded because the
/// in-transaction dedup decision pointed at a different candidate.
pub fn note_stale_race() {
    METRICS.stale_race.fetch_add(1, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// Test-only injection hook — lets integration tests replace the real LLM
// call with a canned verdict without wiring a whole provider stack.
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod test_hook {
    use super::*;
    use std::sync::Mutex;

    pub(crate) type MockFn =
        Box<dyn Fn(&MemorySnippet, &MemorySnippet) -> Option<VerdictResult> + Send + Sync>;

    static MOCK: Mutex<Option<MockFn>> = Mutex::new(None);

    /// Install a mock classifier. Returned guard uninstalls on drop so tests
    /// can't leak state to each other.
    pub(crate) struct MockGuard;
    impl Drop for MockGuard {
        fn drop(&mut self) {
            *MOCK.lock().unwrap() = None;
        }
    }
    pub(crate) fn install(f: MockFn) -> MockGuard {
        *MOCK.lock().unwrap() = Some(f);
        MockGuard
    }

    pub(crate) fn dispatch(
        existing: &MemorySnippet,
        incoming: &MemorySnippet,
    ) -> Option<Option<VerdictResult>> {
        MOCK.lock().unwrap().as_ref().map(|f| f(existing, incoming))
    }
}

/// The LLM's classification of how the incoming memory relates to the existing one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InsertionVerdict {
    /// Incoming memory adds no new information — discard it, boost existing.
    Ignore,
    /// Incoming is a newer/more accurate version of the same fact — replace existing content.
    Update,
    /// Both contain complementary information — synthesize a unified record.
    Merge,
    /// Related but semantically distinct — create a new record, link them.
    CreateNew,
}

/// The classifier's structured output.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerdictResult {
    pub verdict: InsertionVerdict,
    /// Present only for `Update` and `Merge` — LLM-produced synthesized content.
    #[serde(default)]
    pub synthesized: Option<String>,
    /// One-sentence rationale. Useful for shadow-mode evaluation and future provenance.
    #[serde(default)]
    pub reasoning: Option<String>,
}

const CLASSIFY_SYSTEM_PROMPT: &str = r#"You classify how an INCOMING memory relates to an EXISTING memory.

Output one of four verdicts:
- "ignore": incoming adds no new information; discard it
- "update": incoming is a newer/more accurate version of the same fact; replace existing content
- "merge": both hold complementary information; produce a unified synthesis
- "create_new": semantically distinct though topically related; keep both

Rules:
- Prefer "create_new" over "merge" when topics or entities differ meaningfully.
- For "update" and "merge", produce a concise synthesized summary (under 500 chars)
  that preserves temporal anchors (dates) and unique details from both inputs.
- Never fabricate facts not present in either input.
- Keep reasoning to one sentence.

Output a single JSON object with keys: verdict, synthesized (string|null), reasoning (string).
No markdown, no code fences."#;

fn build_user_message(existing: &MemorySnippet, incoming: &MemorySnippet) -> String {
    format!(
        "EXISTING:\ntopic: {}\nsummary: {}\ncontent: {}\n\nINCOMING:\ntopic: {}\nsummary: {}\ncontent: {}",
        existing.topic,
        existing.summary,
        truncate_chars(&existing.content, 1500),
        incoming.topic,
        incoming.summary,
        truncate_chars(&incoming.content, 1500),
    )
}

fn truncate_chars(s: &str, max: usize) -> String {
    let mut out: String = s.chars().take(max).collect();
    if s.chars().count() > max {
        out.push('…');
    }
    out
}

/// Minimal view of a memory needed for classification.
#[derive(Debug, Clone)]
pub struct MemorySnippet {
    pub topic: String,
    pub summary: String,
    pub content: String,
}

impl From<&crate::types::Memory> for MemorySnippet {
    fn from(m: &crate::types::Memory) -> Self {
        Self {
            topic: m.topic.clone(),
            summary: m.summary.clone(),
            content: m.content.clone(),
        }
    }
}

// ---------------------------------------------------------------------------
// Gray-zone gate — only ask LLM when raw similarity is ambiguous
// ---------------------------------------------------------------------------

/// Gray zone: raw similarity ranges where LLM classification is worth the cost.
/// Below `LOW`: obviously distinct, create new without asking.
/// Above `HIGH`: obviously same, merge without asking.
/// Between: ambiguous, classifier adds value.
pub const GRAYZONE_LOW: f32 = 0.50;
pub const GRAYZONE_HIGH: f32 = 0.85;

/// Returns true if a similarity score sits in the gray zone that benefits
/// from LLM classification.
pub fn is_gray_zone(similarity: f32) -> bool {
    (GRAYZONE_LOW..GRAYZONE_HIGH).contains(&similarity)
}

// ---------------------------------------------------------------------------
// Public entry point (sync, blocks on async internally — mirrors expand.rs)
// ---------------------------------------------------------------------------

/// Classify the relationship between two memories. Returns `None` on any
/// failure (no LLM configured, API error, parse error). Never panics.
pub fn classify_insertion(
    config: &ReinConfig,
    existing: &MemorySnippet,
    incoming: &MemorySnippet,
) -> Option<VerdictResult> {
    // Test-only: short-circuit to mock classifier if one is installed.
    #[cfg(test)]
    {
        if let Some(mock_result) = test_hook::dispatch(existing, incoming) {
            METRICS.attempted.fetch_add(1, Ordering::Relaxed);
            if mock_result.is_some() {
                METRICS.success.fetch_add(1, Ordering::Relaxed);
            }
            return mock_result;
        }
    }
    let classifier = build_classifier(config)?;
    METRICS.attempted.fetch_add(1, Ordering::Relaxed);
    let user_msg = build_user_message(existing, incoming);

    let result = if let Ok(handle) = tokio::runtime::Handle::try_current() {
        tokio::task::block_in_place(|| handle.block_on(classifier.classify(&user_msg)))
    } else {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .ok()?;
        rt.block_on(classifier.classify(&user_msg))
    };

    match result {
        Ok(v) => {
            METRICS.success.fetch_add(1, Ordering::Relaxed);
            Some(v)
        }
        Err(e) => {
            if is_parse_error(&e.to_string()) {
                METRICS.parse_err.fetch_add(1, Ordering::Relaxed);
            } else {
                METRICS.http_err.fetch_add(1, Ordering::Relaxed);
            }
            tracing::debug!("intelligent_merge classify failed: {e}");
            None
        }
    }
}

/// Whether a classify error is about the model's answer rather than the
/// call: a response without the expected field, or a verdict that does not
/// parse (`parse_verdict` reports those through `unparseable_output_error`).
fn is_parse_error(msg: &str) -> bool {
    msg.contains("JSON parse")
        || msg.contains("missing ")
        || msg.contains("failed to parse")
        || msg.contains("unparseable")
}

// ---------------------------------------------------------------------------
// Backend selection (reuses Gemini / OMLX pattern from expand.rs)
// ---------------------------------------------------------------------------

enum ClassifierKind {
    Gemini(GeminiClassifier),
    Omlx(OmlxClassifier),
}

impl ClassifierKind {
    async fn classify(&self, user_msg: &str) -> ReinResult<VerdictResult> {
        match self {
            Self::Gemini(c) => c.classify(user_msg).await,
            Self::Omlx(c) => c.classify(user_msg).await,
        }
    }
}

fn build_classifier(config: &ReinConfig) -> Option<ClassifierKind> {
    // v0.27.1 B2: the resolver replicates v0.26.x's "prefer dedicated
    // [intelligent_merge] section, fall back to [query_expansion]"
    // semantic for `extract.intelligent_merge` (see config.rs §8.1
    // fall-through chain). Just call resolve_llm_for and trust it.
    let r = config.resolve_llm_for("extract.intelligent_merge").ok()?;

    // For api_key + disable_thinking, mirror the v0.26.x source-block
    // selection: when the resolver chose the dedicated `[intelligent_merge]`
    // provider, read those struct fields; otherwise use `[query_expansion]`.
    // We detect "dedicated section was used" by checking the section
    // explicit provider string — if it parses to a concrete provider, the
    // resolver took the dedicated path.
    let used_dedicated = matches!(
        config.intelligent_merge.resolved_provider(),
        Provider::Google | Provider::Omlx
    );

    match r.provider {
        Provider::Google => {
            // Codex R4 P2 fix — honor resolver's api_key_env first.
            // Falls back to v0.26.x section-specific TOML field for
            // operators who haven't migrated.
            let api_key = crate::extract::llm::resolved_api_key(&r).or_else(|| {
                if used_dedicated {
                    config.intelligent_merge.google.api_key.clone()
                } else {
                    config.query_expansion.google.api_key.clone()
                }
            })?;
            Some(ClassifierKind::Gemini(GeminiClassifier {
                client: crate::search::cache::http_client_15s(),
                api_key,
                endpoint: r.endpoint,
                model: r.model,
            }))
        }
        Provider::Omlx => Some(ClassifierKind::Omlx(OmlxClassifier {
            client: crate::search::cache::http_client_15s(),
            endpoint: r.endpoint.clone(),
            model: r.model.clone(),
            disable_thinking: r.disable_thinking,
            api_key: crate::extract::llm::resolved_api_key(&r),
            auth_header: r.auth_header,
        })),
        Provider::None => None,
    }
}

struct GeminiClassifier {
    client: &'static Client,
    api_key: String,
    endpoint: String,
    model: String,
}

impl GeminiClassifier {
    async fn classify(&self, user_msg: &str) -> ReinResult<VerdictResult> {
        let prompt = format!("{CLASSIFY_SYSTEM_PROMPT}\n\n{user_msg}");
        let url = format!(
            "{}/v1beta/models/{}:generateContent",
            self.endpoint, self.model
        );
        let body = json!({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.1
            }
        });

        let resp = self
            .client
            .post(&url)
            .header("x-goog-api-key", &self.api_key)
            .json(&body)
            .send()
            .await?;
        let status = resp.status();
        let text_body = resp.text().await?;
        if !status.is_success() {
            return Err(ReinError::Extract(crate::types::provider_status_error(
                "Gemini classify API",
                status,
                &text_body,
            )));
        }

        let parsed: Value =
            serde_json::from_str(&text_body).map_err(|e| ReinError::Extract(e.to_string()))?;
        let content = parsed["candidates"][0]["content"]["parts"][0]["text"]
            .as_str()
            .ok_or_else(|| {
                ReinError::Extract("missing candidates[0].content.parts[0].text".into())
            })?;
        parse_verdict(content)
    }
}

struct OmlxClassifier {
    client: &'static Client,
    endpoint: String,
    model: String,
    disable_thinking: bool,
    api_key: Option<String>,
    auth_header: crate::vendors::AuthHeader,
}

impl OmlxClassifier {
    fn authed(&self, rb: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.api_key {
            Some(key) => rb.header(
                self.auth_header.header_name(),
                self.auth_header.header_value(key),
            ),
            None => rb,
        }
    }

    async fn classify(&self, user_msg: &str) -> ReinResult<VerdictResult> {
        let system_msg = if self.disable_thinking {
            format!("/no_think\n{CLASSIFY_SYSTEM_PROMPT}")
        } else {
            CLASSIFY_SYSTEM_PROMPT.to_string()
        };
        let url = format!("{}/chat/completions", self.endpoint);
        let make_body = |use_json_mode: bool| {
            let mut body = json!({
                "model": &self.model,
                "messages": [
                    {"role": "system", "content": &system_msg},
                    {"role": "user", "content": user_msg}
                ],
                "temperature": 0.1
            });
            if use_json_mode {
                body["response_format"] = json!({"type": "json_object"});
            }
            body
        };

        // Mirror expand.rs/rerank_llm.rs: try with JSON mode first; some local
        // models (llama.cpp, older vLLM, Ollama variants) reject response_format
        // and would otherwise send the classifier silently to the fallback path.
        let text_body = match self
            .authed(self.client.post(&url))
            .json(&make_body(true))
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => resp.text().await?,
            _ => {
                tracing::info!(
                    "intelligent_merge OMLX JSON mode failed, retrying without response_format"
                );
                let resp = self
                    .authed(self.client.post(&url))
                    .json(&make_body(false))
                    .send()
                    .await?;
                let status = resp.status();
                let body = resp.text().await?;
                if !status.is_success() {
                    return Err(ReinError::Extract(crate::types::provider_status_error(
                        "OMLX classify API",
                        status,
                        &body,
                    )));
                }
                body
            }
        };

        let parsed: Value =
            serde_json::from_str(&text_body).map_err(|e| ReinError::Extract(e.to_string()))?;
        let content = parsed["choices"][0]["message"]["content"]
            .as_str()
            .ok_or_else(|| ReinError::Extract("missing choices[0].message.content".into()))?;
        parse_verdict(content)
    }
}

// ---------------------------------------------------------------------------
// Response parsing
// ---------------------------------------------------------------------------

fn parse_verdict(content: &str) -> ReinResult<VerdictResult> {
    let cleaned = strip_fences(content);
    let v: VerdictResult = serde_json::from_str(&cleaned).map_err(|e| {
        ReinError::Extract(format!(
            "{} ({e})",
            crate::types::unparseable_output_error("merge verdict", &cleaned)
        ))
    })?;
    // Ignore/CreateNew should never carry synthesized content — clear it.
    let cleared = matches!(
        v.verdict,
        InsertionVerdict::Ignore | InsertionVerdict::CreateNew
    );
    Ok(VerdictResult {
        synthesized: if cleared { None } else { v.synthesized },
        ..v
    })
}

fn strip_fences(s: &str) -> String {
    let s = if let Some(idx) = s.rfind("</think>") {
        const TAG_LEN: usize = "</think>".len();
        s.get(idx + TAG_LEN..).unwrap_or("").trim()
    } else {
        s.trim()
    };
    if let Some(rest) = s.strip_prefix("```json") {
        rest.strip_suffix("```").unwrap_or(rest).trim().to_string()
    } else if let Some(rest) = s.strip_prefix("```") {
        rest.strip_suffix("```").unwrap_or(rest).trim().to_string()
    } else {
        s.to_string()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    // A verdict that does not parse counts as a parse error, not an HTTP one.
    #[test]
    fn unparseable_verdict_is_classified_as_parse_error() {
        let err = super::parse_verdict("not json at all").unwrap_err();
        assert!(super::is_parse_error(&err.to_string()), "{err}");
        assert!(super::is_parse_error("missing choices[0].message.content"));
        assert!(!super::is_parse_error("HTTP 503 Service Unavailable"));
    }

    use super::*;

    #[test]
    fn gray_zone_bounds() {
        assert!(!is_gray_zone(0.0));
        assert!(!is_gray_zone(GRAYZONE_LOW - 0.01));
        assert!(is_gray_zone(GRAYZONE_LOW));
        assert!(is_gray_zone(0.7));
        assert!(!is_gray_zone(GRAYZONE_HIGH));
        assert!(!is_gray_zone(1.0));
    }

    #[test]
    fn parse_all_four_verdicts() {
        let cases = [
            (
                r#"{"verdict":"ignore","reasoning":"duplicate"}"#,
                InsertionVerdict::Ignore,
            ),
            (
                r#"{"verdict":"update","synthesized":"new text","reasoning":"newer"}"#,
                InsertionVerdict::Update,
            ),
            (
                r#"{"verdict":"merge","synthesized":"combined","reasoning":"complementary"}"#,
                InsertionVerdict::Merge,
            ),
            (
                r#"{"verdict":"create_new","reasoning":"different"}"#,
                InsertionVerdict::CreateNew,
            ),
        ];
        for (json, expected) in cases {
            let v = parse_verdict(json).unwrap();
            assert_eq!(v.verdict, expected);
        }
    }

    #[test]
    fn ignore_verdict_drops_synthesized() {
        // LLM sometimes fills synthesized even when verdict is ignore — we clear it.
        let v = parse_verdict(r#"{"verdict":"ignore","synthesized":"oops","reasoning":"dup"}"#)
            .unwrap();
        assert!(v.synthesized.is_none());
    }

    #[test]
    fn strip_think_block() {
        let s = "<think>reasoning</think>\n{\"verdict\":\"ignore\"}";
        assert_eq!(strip_fences(s), "{\"verdict\":\"ignore\"}");
    }

    #[test]
    fn strip_json_fence() {
        let s = "```json\n{\"verdict\":\"ignore\"}\n```";
        assert_eq!(strip_fences(s), "{\"verdict\":\"ignore\"}");
    }

    #[test]
    fn truncate_chars_safe_on_cjk() {
        let s = "中文测试".repeat(500); // 2000 CJK chars
        let truncated = truncate_chars(&s, 100);
        // 100 chars + ellipsis
        assert_eq!(truncated.chars().count(), 101);
    }

    #[test]
    fn classify_insertion_mock_end_to_end() {
        // Single test that exercises both Some and None mock paths back-to-back.
        // Combined into one test function because the mock hook is a global
        // Mutex — parallel test execution would race with each other's guards.
        let cfg = ReinConfig::default();
        let a = MemorySnippet {
            topic: "t".into(),
            summary: "existing-sum".into(),
            content: "existing-content".into(),
        };
        let b = MemorySnippet {
            topic: "t".into(),
            summary: "incoming-sum".into(),
            content: "incoming-content".into(),
        };

        // Path 1: mock returns Some(Merge, synthesized).
        {
            let _guard = test_hook::install(Box::new(|_existing, incoming| {
                Some(VerdictResult {
                    verdict: InsertionVerdict::Merge,
                    synthesized: Some(format!("synthesized for: {}", incoming.summary)),
                    reasoning: Some("mocked for test".into()),
                })
            }));
            let v = classify_insertion(&cfg, &a, &b).expect("mock should return Some");
            assert_eq!(v.verdict, InsertionVerdict::Merge);
            assert_eq!(
                v.synthesized,
                Some("synthesized for: incoming-sum".to_string())
            );
            assert_eq!(v.reasoning.as_deref(), Some("mocked for test"));
        } // guard drops → mock uninstalled

        // Path 2: mock returns None → classifier reports failure.
        {
            let _guard = test_hook::install(Box::new(|_a, _b| None));
            let result = classify_insertion(&cfg, &a, &b);
            assert!(result.is_none());
        }
    }

    #[test]
    fn build_user_message_layout() {
        let existing = MemorySnippet {
            topic: "a".into(),
            summary: "sa".into(),
            content: "ca".into(),
        };
        let incoming = MemorySnippet {
            topic: "b".into(),
            summary: "sb".into(),
            content: "cb".into(),
        };
        let msg = build_user_message(&existing, &incoming);
        assert!(msg.contains("EXISTING:"));
        assert!(msg.contains("INCOMING:"));
        assert!(msg.contains("sa"));
        assert!(msg.contains("sb"));
    }
}
