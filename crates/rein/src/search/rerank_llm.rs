use crate::config::{Provider, ReinConfig};
use crate::types::error::{ReinError, ReinResult};
use crate::types::Memory;
use reqwest::Client;
use serde_json::{json, Value};

const RERANK_SYSTEM_PROMPT: &str = r#"You are a memory relevance scoring system. Given a search query and a list of stored memories, rate each memory's relevance to the query.

Output a JSON object: {"scores": [s1, s2, ...]}
Each score is a float from 0.0 (irrelevant) to 1.0 (highly relevant).
The scores array must have exactly the same length as the number of memories provided.

Scoring guidelines:
- 0.9-1.0: Direct answer to the query
- 0.7-0.8: Closely related, provides useful context
- 0.4-0.6: Somewhat related, tangentially useful
- 0.1-0.3: Barely related
- 0.0: Completely irrelevant
- Consider both semantic similarity and factual relevance
- Support both English and Chinese"#;

// ---------------------------------------------------------------------------
// Gemini reranker
// ---------------------------------------------------------------------------

struct GeminiReranker {
    client: &'static Client,
    api_key: String,
    endpoint: String,
    model: String,
}

impl GeminiReranker {
    fn new(api_key: String, endpoint: String, model: String) -> Self {
        Self {
            client: crate::search::cache::http_client_15s(),
            api_key,
            endpoint,
            model,
        }
    }

    async fn rerank(&self, query: &str, candidates: &[(Memory, f32)]) -> ReinResult<Vec<f32>> {
        let memories_text = format_candidates(candidates);
        let prompt = format!(
            "{}\n\nQuery: \"{}\"\n\nMemories:\n{}",
            RERANK_SYSTEM_PROMPT, query, memories_text
        );
        let url = format!(
            "{}/v1beta/models/{}:generateContent",
            self.endpoint, self.model
        );
        let body = json!({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.0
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
                "Gemini rerank API",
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

        parse_rerank_response(content, candidates.len())
    }
}

// ---------------------------------------------------------------------------
// OMLX reranker (OpenAI-compatible)
// ---------------------------------------------------------------------------

struct OmlxReranker {
    client: &'static Client,
    endpoint: String,
    model: String,
    disable_thinking: bool,
    /// Canonical vendor name; selects the request dialect.
    provider_name: String,
    api_key: Option<String>,
    auth_header: crate::vendors::AuthHeader,
}

impl OmlxReranker {
    fn from_resolved(r: &crate::config::ResolvedLlmConfig) -> Self {
        Self {
            client: crate::search::cache::http_client_20s(),
            endpoint: r.endpoint.clone(),
            model: r.model.clone(),
            disable_thinking: r.disable_thinking,
            provider_name: r.provider_name.clone(),
            api_key: crate::extract::llm::resolved_api_key(r),
            auth_header: r.auth_header,
        }
    }

    fn authed(&self, rb: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.api_key {
            Some(key) => rb.header(
                self.auth_header.header_name(),
                self.auth_header.header_value(key),
            ),
            None => rb,
        }
    }

    async fn rerank(&self, query: &str, candidates: &[(Memory, f32)]) -> ReinResult<Vec<f32>> {
        let memories_text = format_candidates(candidates);
        let user_msg = format!("Query: \"{}\"\n\nMemories:\n{}", query, memories_text);
        let url = format!("{}/chat/completions", self.endpoint);
        let disable_thinking = self.disable_thinking;
        let make_body = |use_json_mode: bool| {
            crate::vendors::chat_request_body(
                &self.provider_name,
                &self.model,
                RERANK_SYSTEM_PROMPT,
                &user_msg,
                0.0,
                use_json_mode,
                disable_thinking,
            )
        };

        let text_body = match self
            .authed(self.client.post(&url))
            .json(&make_body(true))
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => resp.text().await?,
            _ => {
                tracing::info!("OMLX rerank JSON mode failed, retrying without response_format");
                let resp = self
                    .authed(self.client.post(&url))
                    .json(&make_body(false))
                    .send()
                    .await?;
                let status = resp.status();
                let body = resp.text().await?;
                if !status.is_success() {
                    return Err(ReinError::Extract(crate::types::provider_status_error(
                        "OMLX rerank API",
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

        parse_rerank_response(content, candidates.len())
    }
}

// ---------------------------------------------------------------------------
// Enum dispatch
// ---------------------------------------------------------------------------

enum RerankerKind {
    Gemini(GeminiReranker),
    Omlx(OmlxReranker),
}

impl RerankerKind {
    async fn rerank(&self, query: &str, candidates: &[(Memory, f32)]) -> ReinResult<Vec<f32>> {
        match self {
            Self::Gemini(r) => r.rerank(query, candidates).await,
            Self::Omlx(r) => r.rerank(query, candidates).await,
        }
    }
}

fn create_reranker(config: &ReinConfig) -> Option<RerankerKind> {
    let r = config.resolve_llm_for("search.llm_reranker").ok()?;
    match r.provider {
        Provider::Google => {
            // Codex R2 P2 fix — honor resolver's api_key_env first, fall back
            // to the v0.26.x `[query_expansion.google].api_key` location for
            // back-compat with operators not migrated to `[llm]`.
            let api_key = crate::extract::llm::resolved_api_key(&r)
                .or_else(|| config.query_expansion.google.api_key.clone())?;
            Some(RerankerKind::Gemini(GeminiReranker::new(
                api_key, r.endpoint, r.model,
            )))
        }
        Provider::Omlx => Some(RerankerKind::Omlx(OmlxReranker::from_resolved(&r))),
        Provider::None => None,
    }
}

// ---------------------------------------------------------------------------
// Public entry point (sync)
// ---------------------------------------------------------------------------

/// Rerank candidates using LLM. Returns new scores aligned with input order.
/// Falls back to original scores on failure.
pub fn rerank_with_llm(config: &ReinConfig, query: &str, candidates: &[(Memory, f32)]) -> Vec<f32> {
    let reranker = match create_reranker(config) {
        Some(r) => r,
        None => return candidates.iter().map(|(_, s)| *s).collect(),
    };

    let top_n = config.search.llm_reranker_top_n.min(candidates.len());
    // Nothing to rerank (`llm_reranker_top_n = 0` or no candidates): skip
    // the LLM call, which would otherwise be made over an empty list.
    if top_n == 0 {
        return candidates.iter().map(|(_, s)| *s).collect();
    }

    // Check in-memory cache (key = query + candidate revisions in input order —
    // order matters because the cached score vector is positionally aligned
    // with the candidate list)
    let cache_k = rerank_cache_key(query, &candidates[..top_n]);
    if let Ok(cache) = crate::search::cache::rerank_cache().lock() {
        if let Some(cached) = cache.get(&cache_k) {
            if cached.len() == top_n {
                tracing::debug!("reranker cache hit");
                // Cache holds RAW LLM scores: the envelope permutation must
                // be recomputed against THIS call's linear scores — the same
                // (query, ids) key can recur with a different score envelope
                // once adaptive state moves, and caching reassigned scores
                // would replay a stale envelope.
                let existing: Vec<f32> = candidates[..top_n].iter().map(|(_, s)| *s).collect();
                let mut scores = envelope_permuted_scores(&cached, &existing);
                scores.extend(candidates[top_n..].iter().map(|(_, s)| *s));
                return scores;
            }
        }
    }

    let rerank_start = std::time::Instant::now();

    let result = if let Ok(handle) = tokio::runtime::Handle::try_current() {
        tokio::task::block_in_place(|| {
            handle.block_on(reranker.rerank(query, &candidates[..top_n]))
        })
    } else {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| ReinError::Extract(format!("failed to create runtime: {e}")))
            .and_then(|rt| rt.block_on(reranker.rerank(query, &candidates[..top_n])))
    };

    match result {
        Ok(raw_scores) => {
            tracing::info!(
                count = raw_scores.len(),
                elapsed_ms = rerank_start.elapsed().as_millis() as u64,
                "llm reranked"
            );
            // Store RAW LLM scores in cache (see cache-hit comment above).
            if let Ok(mut cache) = crate::search::cache::rerank_cache().lock() {
                cache.put(cache_k, raw_scores.clone());
            }
            // Score-envelope-preserving permutation: only the LLM's ORDER is
            // used — the candidates' existing scores are redistributed by
            // that order. No scale bridge (the old `*2.0`), no alien score
            // axis mixed into the post-collapse population, and a monotone
            // rank→score mapping means the collapse-time max() picks the
            // best LLM rank among raw duplicates.
            let existing: Vec<f32> = candidates[..top_n].iter().map(|(_, s)| *s).collect();
            let mut scores = envelope_permuted_scores(&raw_scores, &existing);
            // Append original scores for candidates beyond top_n
            scores.extend(candidates[top_n..].iter().map(|(_, s)| *s));
            scores
        }
        Err(e) => {
            tracing::warn!(
                elapsed_ms = rerank_start.elapsed().as_millis() as u64,
                "llm reranking failed, keeping linear scores: {e}"
            );
            candidates.iter().map(|(_, s)| *s).collect()
        }
    }
}

/// Score-envelope-preserving permutation (2026-06-02 audit D-item, the
/// param-free correction of the #24 listwise proposal): take the LLM's
/// relevance ORDER and reassign the candidates' EXISTING scores by that
/// order — LLM rank 1 receives the highest existing score, rank 2 the
/// second highest, and so on.
///
/// Properties (all parameter-free):
/// - zero constants: no scale bridge between the LLM's [0,1] and the linear
///   reranker's axis — the output score multiset IS the input multiset, so
///   reranked and non-reranked results stay on one comparable axis;
/// - an identity ordering is an exact no-op;
/// - the sort is stable on the original index, so a degenerate constant
///   response ("all 0.8") ties everywhere and degrades to the identity —
///   it can no longer flatten the ranking;
/// - deriving the order from scores via sort ALWAYS yields a valid
///   permutation (no duplicate / missing positions to reconcile, unlike a
///   rank-list response protocol).
///
/// `llm_scores` and `existing` must be positionally aligned with the same
/// candidate list. Mismatched lengths fall back to `existing` unchanged
/// (defensive — `parse_rerank_response` already enforces the length).
fn envelope_permuted_scores(llm_scores: &[f32], existing: &[f32]) -> Vec<f32> {
    if llm_scores.len() != existing.len() {
        return existing.to_vec();
    }
    let n = existing.len();
    // Candidate indices ordered by LLM relevance (desc), stable by index.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        llm_scores[b]
            .partial_cmp(&llm_scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    // The existing score envelope, best first.
    let mut envelope: Vec<f32> = existing.to_vec();
    envelope.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let mut out = vec![0.0f32; n];
    for (rank, &candidate_idx) in order.iter().enumerate() {
        out[candidate_idx] = envelope[rank];
    }
    out
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Cache identity: the query plus, per candidate in input order, its id and
/// revision stamp. The prompt is built from mutable topic / content, so a key
/// on ids alone replayed pre-edit judgments for up to an hour after a memory
/// changed (`updated_at` moves on every semantic edit).
fn rerank_cache_key(query: &str, candidates: &[(Memory, f32)]) -> String {
    let revisions: Vec<String> = candidates
        .iter()
        .map(|(m, _)| format!("{}@{}", m.id, m.updated_at.timestamp_millis()))
        .collect();
    let mut parts: Vec<&str> = vec![query];
    parts.extend(revisions.iter().map(String::as_str));
    crate::search::cache::cache_key(&parts)
}

fn format_candidates(candidates: &[(Memory, f32)]) -> String {
    candidates
        .iter()
        .enumerate()
        .map(|(i, (mem, _score))| {
            let preview: String = mem.content.chars().take(200).collect();
            let date = mem.created_at.format("%Y-%m-%d");
            format!(
                "{}. [{}] {} (created: {}, accessed: {} times)",
                i + 1,
                mem.topic,
                preview,
                date,
                mem.access_count
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn parse_rerank_response(content: &str, expected_len: usize) -> ReinResult<Vec<f32>> {
    let cleaned = strip_code_fences(content);
    let parsed: Value = serde_json::from_str(&cleaned)
        .map_err(|e| ReinError::Extract(format!("failed to parse rerank JSON: {e}")))?;

    // Try {"scores": [...]} format
    let arr = if let Some(arr) = parsed.get("scores").and_then(|v| v.as_array()) {
        arr.clone()
    } else if let Some(arr) = parsed.as_array() {
        arr.clone()
    } else {
        return Err(ReinError::Extract(
            "rerank response must be {\"scores\": [...]} or [...]".into(),
        ));
    };

    // Strict validation: length mismatch or non-finite scores → reject (caller falls back
    // to linear scores). Silent padding obscures LLM misbehavior and corrupts ordering.
    if arr.len() != expected_len {
        return Err(ReinError::Extract(format!(
            "rerank length mismatch: expected {}, got {}",
            expected_len,
            arr.len()
        )));
    }

    let mut scores: Vec<f32> = Vec::with_capacity(expected_len);
    for (i, v) in arr.iter().enumerate() {
        let raw = v.as_f64().ok_or_else(|| {
            ReinError::Extract(format!("rerank score at index {i} is not a number"))
        })?;
        if !raw.is_finite() {
            return Err(ReinError::Extract(format!(
                "rerank score at index {i} is not finite: {raw}"
            )));
        }
        scores.push((raw as f32).clamp(0.0, 1.0));
    }
    Ok(scores)
}

fn strip_code_fences(s: &str) -> String {
    // `rfind` matches search/expand.rs so nested or repeated <think> blocks
    // don't leave the opening tag in the parse buffer — the last
    // </think> is always the closure of the outermost block.
    let s = if let Some(idx) = s.rfind("</think>") {
        s[idx + 8..].trim()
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
// Strong signal detection
// ---------------------------------------------------------------------------

/// Detect if BM25 top result is significantly stronger than runner-up.
/// Returns true if we should skip LLM reranking (and optionally expansion).
///
/// Uses default thresholds (ratio=1.5, single=3.0). Call
/// [`detect_strong_signal_with_thresholds`] to pass config-driven values.
pub fn detect_strong_signal(fts_ranked: &[(String, f32)]) -> bool {
    detect_strong_signal_with_thresholds(fts_ranked, 1.5, 3.0)
}

/// Config-driven variant: `ratio` is the top1/top2 bypass ratio; `single` is the
/// min BM25 score for a lone positive result to count as strong.
pub fn detect_strong_signal_with_thresholds(
    fts_ranked: &[(String, f32)],
    ratio: f32,
    single: f32,
) -> bool {
    if fts_ranked.len() < 2 {
        return false;
    }

    let mut scores: Vec<f32> = fts_ranked
        .iter()
        .map(|(_, s)| *s)
        .filter(|s| *s > 0.0) // Only positive Tantivy scores, not FTS5 rank sentinels
        .collect();
    scores.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));

    if scores.len() < 2 {
        return scores.len() == 1 && scores[0] >= single;
    }

    let top1 = scores[0];
    let top2 = scores[1];

    if top2.is_finite() && top1.is_finite() && top2 > 0.0 && top1 / top2 >= ratio {
        tracing::debug!(
            top1,
            top2,
            ratio = top1 / top2,
            "strong BM25 signal detected"
        );
        return true;
    }

    false
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn test_memory(id: &str, updated_at: chrono::DateTime<chrono::Utc>) -> Memory {
        use crate::types::{Importance, MemoryLayer, MemoryStatus, MemoryTier, Source};
        Memory {
            id: id.to_string(),
            layer: MemoryLayer::LTM,
            topic: "t".to_string(),
            summary: "s".to_string(),
            content: "c".to_string(),
            keywords: vec![],
            importance: Importance::Medium,
            source: Source::Manual,
            strength: 1.0,
            decay_lambda: 0.02,
            access_count: 0,
            superseded_by: None,
            canonical_id: None,
            support_count: 1,
            merge_count: 0,
            dedup_confidence: 1.0,
            source_diversity: 1.0,
            contradiction_score: 0.0,
            related_ids: vec![],
            concept_ids: vec![],
            status: MemoryStatus::Active,
            embedding: None,
            tier: MemoryTier::Warm,
            cluster_id: None,
            archival_summary: None,
            archival_summary_at: None,
            archival_summary_version: None,
            created_at: updated_at,
            updated_at,
            last_accessed: updated_at,
        }
    }

    #[test]
    fn rerank_with_llm_top_n_zero_makes_no_call() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();

        let mut config = ReinConfig::default();
        config.search.llm_reranker = "omlx".to_string();
        config.search.llm_reranker_top_n = 0;
        config.query_expansion.omlx.endpoint = format!("http://{addr}/v1");
        config.query_expansion.omlx.model = "test-model".to_string();
        assert!(
            create_reranker(&config).is_some(),
            "the test config must resolve to a live reranker"
        );

        let now = chrono::Utc::now();
        let candidates: Vec<(Memory, f32)> = (0..3)
            .map(|i| (test_memory(&format!("m{i}"), now), 0.5 - i as f32 * 0.1))
            .collect();
        let scores = rerank_with_llm(&config, "query", &candidates);
        let original: Vec<f32> = candidates.iter().map(|(_, s)| *s).collect();
        assert_eq!(scores, original);
        assert!(
            matches!(
                listener.accept(),
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock
            ),
            "top_n = 0 must not reach the LLM endpoint"
        );
    }

    #[test]
    fn test_parse_rerank_scores() {
        let input = r#"{"scores": [0.9, 0.3, 0.7]}"#;
        let result = parse_rerank_response(input, 3).unwrap();
        assert_eq!(result.len(), 3);
        assert!((result[0] - 0.9).abs() < 0.01);
    }

    #[test]
    fn test_parse_rerank_bare_array() {
        let input = "[0.8, 0.2, 0.5]";
        let result = parse_rerank_response(input, 3).unwrap();
        assert_eq!(result.len(), 3);
    }

    #[test]
    fn test_parse_rerank_with_fences() {
        let input = "```json\n{\"scores\": [0.5, 0.5]}\n```";
        let result = parse_rerank_response(input, 2).unwrap();
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn test_parse_rerank_clamps() {
        let input = r#"{"scores": [1.5, -0.3]}"#;
        let result = parse_rerank_response(input, 2).unwrap();
        assert!((result[0] - 1.0).abs() < 0.01);
        assert!((result[1] - 0.0).abs() < 0.01);
    }

    #[test]
    fn test_parse_rerank_rejects_length_mismatch() {
        // Short arrays now reject instead of silently padding; caller falls back to linear.
        let input = r#"{"scores": [0.5]}"#;
        assert!(parse_rerank_response(input, 3).is_err());
    }

    #[test]
    fn test_parse_rerank_rejects_too_long() {
        let input = r#"{"scores": [0.5, 0.4, 0.3, 0.2]}"#;
        assert!(parse_rerank_response(input, 2).is_err());
    }

    #[test]
    fn test_parse_rerank_rejects_nonfinite_scores() {
        // Non-finite scores cannot be represented as JSON numbers directly, but a
        // defensive check confirms we never rely on such values passing through.
        let input = r#"{"scores": [0.5, null, 0.3]}"#;
        assert!(parse_rerank_response(input, 3).is_err());
    }

    #[test]
    fn test_strong_signal_detected() {
        let ranked = vec![
            ("a".to_string(), 10.0),
            ("b".to_string(), 3.0),
            ("c".to_string(), 2.0),
        ];
        assert!(detect_strong_signal(&ranked));
    }

    #[test]
    fn test_strong_signal_not_detected() {
        let ranked = vec![
            ("a".to_string(), 5.0),
            ("b".to_string(), 4.5),
            ("c".to_string(), 4.0),
        ];
        assert!(!detect_strong_signal(&ranked));
    }

    #[test]
    fn test_strong_signal_single_result() {
        let ranked = vec![("a".to_string(), 10.0)];
        assert!(!detect_strong_signal(&ranked));
    }

    #[test]
    fn test_strong_signal_single_positive_among_negatives() {
        // FTS5 rank sentinels are negative; only 1 positive score with high BM25 → strong signal
        let ranked = vec![
            ("a".to_string(), 8.0),
            ("b".to_string(), -1.0),
            ("c".to_string(), -2.0),
        ];
        assert!(detect_strong_signal(&ranked)); // Single strong positive hit (>= 3.0)
    }

    #[test]
    fn test_strong_signal_weak_single_positive() {
        // Single positive score but too low → not a strong signal
        let ranked = vec![("a".to_string(), 1.5), ("b".to_string(), -1.0)];
        assert!(!detect_strong_signal(&ranked));
    }

    // ── Score-envelope-preserving permutation ────────────────────────────────

    #[test]
    fn rerank_cache_key_changes_when_a_candidate_is_revised() {
        let mem = test_memory;
        let t0 = chrono::Utc::now();
        let t1 = t0 + chrono::Duration::seconds(5);
        let before = vec![(mem("a", t0), 0.5), (mem("b", t0), 0.4)];
        let same = vec![(mem("a", t0), 0.9), (mem("b", t0), 0.1)];
        let edited = vec![(mem("a", t1), 0.5), (mem("b", t0), 0.4)];
        assert_eq!(rerank_cache_key("q", &before), rerank_cache_key("q", &same));
        assert_ne!(
            rerank_cache_key("q", &before),
            rerank_cache_key("q", &edited)
        );
        assert_ne!(
            rerank_cache_key("q", &before),
            rerank_cache_key("other", &before)
        );
    }

    #[test]
    fn envelope_permutation_reorders_existing_scores() {
        // LLM says candidate 2 is best, then 1, then 0.
        let llm = [0.1, 0.5, 0.9];
        let existing = [0.8, 0.6, 0.2];
        let out = envelope_permuted_scores(&llm, &existing);
        // Envelope {0.8, 0.6, 0.2} redistributed: idx2→0.8, idx1→0.6, idx0→0.2.
        assert_eq!(out, vec![0.2, 0.6, 0.8]);
        // Score multiset preserved exactly — no alien scale enters.
        let mut a = out.clone();
        let mut b = existing.to_vec();
        a.sort_by(|x, y| x.partial_cmp(y).unwrap());
        b.sort_by(|x, y| x.partial_cmp(y).unwrap());
        assert_eq!(a, b);
    }

    #[test]
    fn envelope_permutation_identity_is_noop() {
        // LLM agrees with the existing order → exact no-op.
        let llm = [0.9, 0.5, 0.1];
        let existing = [0.8, 0.6, 0.2];
        assert_eq!(envelope_permuted_scores(&llm, &existing), existing.to_vec());
    }

    #[test]
    fn envelope_permutation_constant_response_is_noop() {
        // Degenerate "all 0.8" LLM response: ties everywhere → stable sort
        // keeps the original index order → identity. The old `*2.0` path
        // would have flattened every score to 1.6.
        let llm = [0.8, 0.8, 0.8, 0.8];
        let existing = [0.9, 0.7, 0.4, 0.1];
        assert_eq!(envelope_permuted_scores(&llm, &existing), existing.to_vec());
    }

    #[test]
    fn envelope_permutation_length_mismatch_falls_back() {
        let llm = [0.9, 0.1];
        let existing = [0.8, 0.6, 0.2];
        assert_eq!(envelope_permuted_scores(&llm, &existing), existing.to_vec());
    }

    #[test]
    fn envelope_permutation_handles_duplicate_existing_scores() {
        // Duplicate envelope values stay duplicated; best LLM rank still
        // receives the top value.
        let llm = [0.2, 0.9, 0.4];
        let existing = [0.5, 0.5, 0.3];
        let out = envelope_permuted_scores(&llm, &existing);
        assert_eq!(out, vec![0.3, 0.5, 0.5]);
    }
}
