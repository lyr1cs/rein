//! Durable persistence helpers shared by hooks and async memory worker.

use crate::config::ReinConfig;
use crate::extract::dedup::normalize_topic_key;
use crate::extract::llm::{ExtractedMemory, ExtractionResult};
use crate::types::traits::MemoryStore;
use crate::types::{Memory, MemoryStatus, MemoryTier};

use super::buffer::store_episode_concept;
use super::parsing::looks_like_secret;
use super::working_set::{update_always_on_index, update_working_set};

#[derive(Debug, Default, Clone)]
pub struct StoreExtractedStats {
    pub stored_count: u32,
    pub stored_ids: Vec<String>,
    pub filtered_count: u32,
    pub secret_filtered_count: u32,
    /// Items dropped because their content exceeds
    /// `MAX_MEMORY_CONTENT_BYTES`, the bound `rein_store` enforces.
    pub oversized_filtered_count: u32,
    pub created_count: u32,
    pub merged_count: u32,
    pub superseded_count: u32,
    /// v1.2 audit F4: items that PASSED filtering/admission but whose
    /// `store_with_dedup` errored (SQLITE_BUSY, disk-full, I/O). Previously
    /// discarded with no trace — the job was marked done and the extracted
    /// memories silently lost.
    pub store_failed_count: u32,
}

#[derive(Debug, Clone, Default)]
struct AdmissionContext {
    cluster_id: Option<u32>,
    cluster_size: usize,
    cluster_avg_strength: f64,
    topic_memories: Vec<Memory>,
    cluster_memories: Vec<Memory>,
}

/// Global admission baseline computed once per batch.
struct AdmissionBaseline {
    recent_avg: f64,
    global_threshold: f64,
}

fn compute_admission_baseline(store: &crate::store::SqliteStore) -> AdmissionBaseline {
    let base = 0.2;
    let recent_avg: f64 = store.conn()
        .query_row(
            "SELECT COALESCE(AVG(strength), 0.5) FROM (SELECT strength FROM memories ORDER BY created_at DESC LIMIT 100)",
            [],
            |r| r.get(0),
        ).unwrap_or(0.5);

    let global = if recent_avg < 0.4 {
        (base * 1.1_f64).min(0.60)
    } else if recent_avg > 0.7 {
        (base * 0.9_f64).max(0.15)
    } else {
        base
    };

    AdmissionBaseline {
        recent_avg,
        global_threshold: global,
    }
}

/// Compute adaptive admission threshold using pre-computed baseline.
fn adaptive_admission_threshold(baseline: &AdmissionBaseline, ctx: &AdmissionContext) -> f64 {
    let global = baseline.global_threshold;
    let recent_avg = baseline.recent_avg;

    if ctx.cluster_id.is_none() {
        return global;
    }

    // Use cluster_avg_strength from AdmissionContext (already computed, no extra DB query)
    let avg = ctx.cluster_avg_strength;
    if avg > 0.0 && recent_avg > 0.0 {
        // Clamp avg to prevent near-zero blowup in the ratio
        let safe_avg = avg.max(0.1);
        let cluster_threshold = (global * (recent_avg / safe_avg)).clamp(0.15, 0.60);
        let blend = (ctx.cluster_size as f64 / 8.0).clamp(0.0, 1.0);
        (global * (1.0 - blend) + cluster_threshold * blend).clamp(0.15, 0.60)
    } else {
        global
    }
}

/// Multi-factor admission score (A-MAC 2026 inspired).
fn multi_factor_admission_score(item: &ExtractedMemory, ctx: &AdmissionContext) -> f64 {
    let llm_conf = item.quality_confidence;

    let topic_novelty = novelty_from_memories(&ctx.topic_memories, &item.content);
    let cluster_novelty = if ctx.cluster_memories.is_empty() {
        topic_novelty
    } else {
        novelty_from_memories(&ctx.cluster_memories, &item.content)
    };
    let novelty_blend = (ctx.cluster_size as f64 / 8.0).clamp(0.0, 1.0);
    let novelty = topic_novelty * (1.0 - novelty_blend) + cluster_novelty * novelty_blend;

    let base_type_prior = {
        let t = item.topic.to_lowercase();
        if ["architecture", "decision", "design"]
            .iter()
            .any(|k| t.contains(k))
        {
            0.9
        } else if ["workflow", "deployment", "config"]
            .iter()
            .any(|k| t.contains(k))
        {
            0.7
        } else if ["debug", "error", "fix"].iter().any(|k| t.contains(k)) {
            0.5
        } else {
            0.6
        }
    };
    let type_prior = if ctx.cluster_avg_strength > 0.75 {
        (base_type_prior + 0.08_f64).min(0.98_f64)
    } else if ctx.cluster_avg_strength < 0.35 && ctx.cluster_size >= 3 {
        (base_type_prior - 0.08_f64).max(0.35_f64)
    } else {
        base_type_prior
    };

    let recency = 0.7;

    if llm_conf < 0.05 {
        return 0.0;
    }

    // Penalize items entering unknown territory (no cluster context = less confidence)
    let cold_start_penalty = if ctx.cluster_size == 0 { 0.02 } else { 0.0 };
    (0.45 * llm_conf + 0.25 * novelty + 0.15 * type_prior + 0.15 * recency - cold_start_penalty)
        .clamp(0.0, 1.0)
}

fn novelty_from_memories(existing: &[Memory], content: &str) -> f64 {
    if existing.is_empty() {
        return 1.0;
    }
    // For small sets, lexical similarity is fine
    if existing.len() <= 10 {
        let max_sim = existing
            .iter()
            .map(|m| crate::extract::similarity(content, &m.content))
            .fold(0.0_f32, f32::max);
        return (1.0 - f64::from(max_sim)).max(0.0);
    }
    // For larger sets, sample top-20 by keyword overlap to avoid O(n) full scan.
    // When keyword overlap is weak (all scores tied at 0), fall back to a content-
    // based lexical scan of a larger sample to avoid missing near-duplicates.
    let content_tokens = crate::extract::tokenize_for_search(content);
    let content_set: std::collections::HashSet<&str> =
        content_tokens.iter().map(|s| s.as_str()).collect();
    let mut scored: Vec<(usize, usize)> = existing
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let overlap = m
                .keywords
                .iter()
                .filter(|k| content_set.contains(k.to_lowercase().as_str()))
                .count();
            (i, overlap)
        })
        .collect();
    scored.sort_by_key(|(_, overlap)| std::cmp::Reverse(*overlap));

    // Check if keyword overlap is meaningful (at least one candidate has overlap > 0)
    let has_meaningful_overlap = scored.first().is_some_and(|(_, overlap)| *overlap > 0);
    let sample_size = if has_meaningful_overlap { 20 } else { 30 };

    let top_k: Vec<&Memory> = scored
        .iter()
        .take(sample_size)
        .map(|(i, _)| &existing[*i])
        .collect();
    let max_sim = top_k
        .iter()
        .map(|m| crate::extract::similarity(content, &m.content))
        .fold(0.0_f32, f32::max);
    (1.0 - f64::from(max_sim)).max(0.0)
}

fn current_topic_memories(store: &crate::store::SqliteStore, topic: &str) -> Vec<Memory> {
    let mut seen = std::collections::HashSet::new();
    let normalized = normalize_topic_key(topic);
    let mut memories = Vec::new();
    for existing_topic in store.list_topics().unwrap_or_default() {
        if normalize_topic_key(&existing_topic) == normalized {
            memories.extend(store.get_by_topic(&existing_topic).unwrap_or_default());
        }
    }

    memories
        .into_iter()
        .filter(|memory| {
            memory.superseded_by.is_none()
                && matches!(memory.status, MemoryStatus::Active | MemoryStatus::Updated)
        })
        .filter(|memory| {
            let canonical_key = store
                .canonical_id_for(&memory.id)
                .unwrap_or_else(|_| memory.id.clone());
            seen.insert(canonical_key)
        })
        .collect()
}

/// Measure how much of this memory's content overlaps with existing concept definitions.
/// Returns a similarity score in [0.0, 1.0]. A high score means the fact is already
/// well-captured by the knowledge graph. Used as a soft signal in admission scoring
/// (reduces novelty) rather than a hard rejection — memories still provide evidence,
/// support counts, and timeline anchors even when a concept already captures the fact.
fn concept_overlap_score(store: &crate::store::SqliteStore, content: &str) -> f32 {
    let keywords = crate::extract::extract_keywords_from_text(content, 5);
    if keywords.is_empty() {
        return 0.0;
    }
    let query = keywords.join(" ");
    let results: Vec<String> = store
        .conn()
        .prepare(
            "SELECT c.definition FROM concepts_fts f
             JOIN concepts c ON c.id = f.id
             WHERE concepts_fts MATCH ?1
             LIMIT 5",
        )
        .ok()
        .and_then(|mut stmt| {
            stmt.query_map(
                rusqlite::params![crate::store::fts::sanitize_fts_query(&query)],
                |row| row.get::<_, String>(0),
            )
            .ok()
            .map(|rows| rows.filter_map(|r| r.ok()).collect())
        })
        .unwrap_or_default();
    results
        .iter()
        .map(|def| crate::extract::similarity(content, def))
        .fold(0.0_f32, f32::max)
}

fn dominant_cluster(memories: &[Memory]) -> Option<u32> {
    let mut counts = std::collections::HashMap::new();
    for memory in memories {
        if let Some(cluster_id) = memory.cluster_id {
            *counts.entry(cluster_id).or_insert(0usize) += 1;
        }
    }
    counts
        .into_iter()
        .max_by_key(|(_, count)| *count)
        .map(|(cluster_id, _)| cluster_id)
}

fn build_admission_context(store: &crate::store::SqliteStore, topic: &str) -> AdmissionContext {
    let topic_memories = current_topic_memories(store, topic);
    let cluster_id = dominant_cluster(&topic_memories);
    let cluster_memories: Vec<Memory> = cluster_id
        .map(|cid| {
            topic_memories
                .iter()
                .filter(|memory| memory.cluster_id == Some(cid))
                .cloned()
                .collect()
        })
        .unwrap_or_default();
    let cluster_avg_strength = if cluster_memories.is_empty() {
        0.0
    } else {
        cluster_memories.iter().map(|m| m.strength).sum::<f64>() / cluster_memories.len() as f64
    };

    AdmissionContext {
        cluster_id,
        cluster_size: cluster_memories.len(),
        cluster_avg_strength,
        topic_memories,
        cluster_memories,
    }
}

/// The contributor entry for memories extracted by rein's own hook runtime:
/// the label the hook determined and the project it fired in.
pub fn hook_provenance(
    agent_label: &str,
    project: Option<&str>,
) -> crate::store::provenance::Provenance {
    crate::store::provenance::Provenance {
        agent: Some(agent_label.to_string()),
        project: project.map(str::to_string),
        origin: crate::store::provenance::ProvenanceOrigin::Hook,
    }
}

/// Store a list of ExtractedMemory items into the database.
/// Filters secrets and deduplicates. Returns (count, stored_ids).
///
/// `agent_label` becomes the `agent:` search keyword; `who` is what
/// `memory_provenance` records for every stored item (see
/// [`store_extracted_report`]).
pub fn store_extracted(
    store: &crate::store::SqliteStore,
    config: &ReinConfig,
    items: Vec<ExtractedMemory>,
    agent_label: &str,
    is_subagent: bool,
    who: &[crate::store::provenance::Provenance],
) -> (u32, Vec<String>) {
    let stats = store_extracted_report(store, config, items, agent_label, is_subagent, who);
    (stats.stored_count, stats.stored_ids)
}

/// Admit and store extracted items.
///
/// `agent_label` is only the `agent:` search keyword. Who contributed is
/// `who`, recorded by the store in the transaction of each write: hook paths
/// pass [`hook_provenance`], an ingest passes its caller and any label the
/// caller claimed, and an empty slice records nobody.
pub fn store_extracted_report(
    store: &crate::store::SqliteStore,
    config: &ReinConfig,
    mut items: Vec<ExtractedMemory>,
    agent_label: &str,
    is_subagent: bool,
    who: &[crate::store::provenance::Provenance],
) -> StoreExtractedStats {
    for item in &mut items {
        crate::extract::postprocess::postprocess(item);
        if !item
            .keywords
            .iter()
            .any(|k| k == &format!("agent:{agent_label}"))
        {
            item.keywords.push(format!("agent:{agent_label}"));
        }
        if is_subagent && !item.keywords.iter().any(|k| k == "source:subagent") {
            item.keywords.push("source:subagent".to_string());
        }
    }

    let mut stats = StoreExtractedStats::default();
    // Compute global baseline once per batch (avoids N redundant DB queries)
    let baseline = compute_admission_baseline(store);
    // Cache admission contexts per normalized topic (avoids rebuilding for same-topic items)
    let mut ctx_cache: std::collections::HashMap<String, AdmissionContext> =
        std::collections::HashMap::new();
    for item in items {
        // Size gate, shared with `rein_store` / `rein_update`: an extracted
        // item becomes a new row as-is (`DedupAction::CreateNew` applies no
        // merge cap), so this is the only bound on what hooks, the proxy and
        // the async worker can create. Logged by size only — the content is
        // memory text and WARN is the default stderr level.
        let content_bytes = item.content.len();
        if content_bytes > crate::ops::handlers::memory::MAX_MEMORY_CONTENT_BYTES {
            stats.oversized_filtered_count += 1;
            tracing::warn!(
                content_bytes,
                max_bytes = crate::ops::handlers::memory::MAX_MEMORY_CONTENT_BYTES,
                "dropping oversized extraction item"
            );
            continue;
        }

        if looks_like_secret(&item.content) {
            stats.secret_filtered_count += 1;
            continue;
        }

        let topic_key = normalize_topic_key(&item.topic);
        let ctx = ctx_cache
            .entry(topic_key)
            .or_insert_with(|| build_admission_context(store, &item.topic));
        let threshold = adaptive_admission_threshold(&baseline, ctx);
        let mut admission = multi_factor_admission_score(&item, ctx);

        // Soft penalty when the fact is already captured as a concept definition.
        // Reduces admission score but does NOT hard-reject — memories still provide
        // evidence, support counts, and timeline anchors.
        let concept_sim = concept_overlap_score(store, &item.content);
        if concept_sim > 0.80 {
            let penalty = (concept_sim as f64 - 0.80) * 0.5; // 0.80→0, 1.0→0.1
            admission = (admission - penalty).max(0.0);
            tracing::debug!(
                "concept overlap ({concept_sim:.2}) reduces admission to {admission:.2}: {}",
                item.summary
            );
        }
        if admission < threshold {
            tracing::debug!(
                "skipping low-quality memory (admission={:.2} < threshold={:.2}): {}",
                admission,
                threshold,
                item.summary
            );
            stats.filtered_count += 1;
            continue;
        }

        let content_for_activation = item.content.clone();
        let memory_summary_len = item.summary.len();
        let importance = item
            .importance
            .parse::<crate::types::Importance>()
            .unwrap_or(crate::types::Importance::Medium);
        let proposed_id = ulid::Ulid::new().to_string();
        let memory = crate::types::Memory {
            id: proposed_id.clone(),
            layer: importance.auto_layer(),
            topic: item.topic,
            summary: item.summary,
            content: item.content,
            keywords: item.keywords,
            importance,
            source: crate::types::Source::Hook,
            strength: item.quality_confidence.max(0.3),
            decay_lambda: config.decay.base_lambda * importance.decay_factor(),
            access_count: 0,
            superseded_by: None,
            canonical_id: None,
            support_count: 1,
            merge_count: 0,
            dedup_confidence: item.quality_confidence as f32,
            source_diversity: 1.0,
            contradiction_score: 0.0,
            related_ids: vec![],
            concept_ids: vec![],
            status: crate::types::MemoryStatus::default(),
            embedding: None,
            tier: MemoryTier::Warm,
            cluster_id: None,
            archival_summary: None,
            archival_summary_at: None,
            archival_summary_version: None,
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
            last_accessed: chrono::Utc::now(),
        };
        match store.store_with_dedup_from_all(
            memory,
            config.search.dedup_similarity as f32,
            config.search.dedup_time_window_days,
            who,
        ) {
            Ok(id) => {
                stats.stored_ids.push(id.clone());
                stats.stored_count += 1;
                if id != proposed_id {
                    stats.merged_count += 1;
                } else {
                    let _ = store.auto_link(&id, config.search.dedup_similarity as f32, 5);
                    let _ = store.activate_related_memories(&content_for_activation, 3);
                    let _ = store.activate_related_concepts(&content_for_activation);
                    let _ = store.apply_evolution(&id, &content_for_activation, None);
                    let superseded_rows: u32 = store
                        .conn()
                        .query_row(
                            "SELECT COUNT(*) FROM memories WHERE superseded_by = ?1",
                            rusqlite::params![&id],
                            |r| r.get(0),
                        )
                        .unwrap_or(0);
                    if superseded_rows > 0 {
                        stats.superseded_count += 1;
                    } else {
                        stats.created_count += 1;
                    }
                }
            }
            // v1.2 audit F4: surface the failure instead of silently dropping
            // an admitted memory. Counted + logged here; callers fail the job
            // when an entire batch was lost so the queue's retry/dead-letter
            // machinery gets a chance instead of marking it done.
            Err(e) => {
                stats.store_failed_count += 1;
                // Identify the item by its proposed id and summary length —
                // the summary is memory content and WARN is the default
                // stderr level.
                tracing::warn!(
                    memory_id = %proposed_id,
                    summary_len = memory_summary_len,
                    error = %e,
                    "store_with_dedup failed for admitted extraction item"
                );
            }
        }
    }
    stats
}

pub(crate) fn surface_memories_for_ids(
    store: &crate::store::SqliteStore,
    ids: &[String],
) -> Vec<ExtractedMemory> {
    let mut seen = std::collections::HashSet::new();
    let mut memories = Vec::new();

    for id in ids {
        let Ok(memory) = store.get_canonical(id) else {
            continue;
        };
        if !seen.insert(memory.id.clone()) {
            continue;
        }

        memories.push(ExtractedMemory {
            topic: memory.topic.clone(),
            summary: memory.summary.clone(),
            content: memory.content.clone(),
            keywords: memory.keywords.clone(),
            importance: format!("{}", memory.importance),
            should_store: true,
            quality_confidence: f64::from(memory.dedup_confidence).max(memory.strength),
        });
    }

    memories
}

pub fn process_quick_extraction(
    config: &ReinConfig,
    extracted: Vec<ExtractedMemory>,
    agent_label: &str,
    is_subagent: bool,
    who: &[crate::store::provenance::Provenance],
) -> anyhow::Result<u32> {
    if extracted.is_empty() {
        return Ok(0);
    }
    let store = config.open_store()?;
    // One question for the whole batch; the stores below run inside it.
    let _hub = store.guard_memory_write()?;
    let stats = store_extracted_report(&store, config, extracted, agent_label, is_subagent, who);
    // v1.2 audit F4: when every admitted item failed to store (transient
    // SQLITE_BUSY / disk pressure), fail the job so the queue retries it
    // instead of marking it done with the extraction silently dropped.
    // Partial success is NOT failed — retrying would re-run the LLM for
    // already-stored items; the failure count is logged per item instead.
    if stats.stored_count == 0 && stats.store_failed_count > 0 {
        anyhow::bail!(
            "all {} admitted extraction items failed to store; retrying job",
            stats.store_failed_count
        );
    }
    let (stored, ids) = (stats.stored_count, stats.stored_ids);
    let memories_for_ws = surface_memories_for_ids(&store, &ids);
    let _ = update_working_set(
        config,
        &memories_for_ws,
        &[],
        None,
        agent_label,
        is_subagent,
    );
    let _ = update_always_on_index(
        config,
        &memories_for_ws,
        &[],
        None,
        agent_label,
        is_subagent,
    );
    Ok(stored)
}

pub fn process_full_extraction(
    config: &ReinConfig,
    mut result: ExtractionResult,
    agent_label: &str,
    is_subagent: bool,
    who: &[crate::store::provenance::Provenance],
) -> anyhow::Result<(u32, u32, u32)> {
    let max_items = config.hooks.max_items_per_session;
    result.memories.truncate(max_items);

    if result.memories.is_empty() && result.concepts.is_empty() && result.episode.is_none() {
        return Ok((0, 0, 0));
    }

    let store = config.open_store()?;
    // One question for the whole batch; the stores below run inside it.
    let _hub = store.guard_memory_write()?;
    let episode_for_ws = result.episode.clone();
    let concepts_for_ws = result.concepts.clone();
    let stats = store_extracted_report(
        &store,
        config,
        result.memories,
        agent_label,
        is_subagent,
        who,
    );
    // v1.2 audit F4: total batch loss → fail the job for retry (nothing —
    // memories, KG units, episode — has been persisted yet at this point).
    if stats.stored_count == 0 && stats.store_failed_count > 0 {
        anyhow::bail!(
            "all {} admitted extraction items failed to store; retrying job",
            stats.store_failed_count
        );
    }
    let (mem_count, memory_ids) = (stats.stored_count, stats.stored_ids);
    let memories_for_ws = surface_memories_for_ids(&store, &memory_ids);
    let _ = update_working_set(
        config,
        &memories_for_ws,
        &concepts_for_ws,
        episode_for_ws.as_ref(),
        agent_label,
        is_subagent,
    );
    let _ = update_always_on_index(
        config,
        &memories_for_ws,
        &concepts_for_ws,
        episode_for_ws.as_ref(),
        agent_label,
        is_subagent,
    );
    let kg_report = store
        .store_knowledge_units_with_sources(&result.concepts, &result.links, &memory_ids)
        .unwrap_or_default();

    let session_concept_ids: Vec<String> = result
        .concepts
        .iter()
        .filter_map(|c| {
            store
                .get_concept(&c.memoir, &c.name)
                .ok()
                .flatten()
                .map(|con| con.id)
        })
        .collect();

    if let Some(ref ep) = result.episode {
        let episode = crate::types::Episode {
            id: String::new(),
            title: ep.title.clone(),
            outcome: ep.outcome.clone(),
            decisions: ep.decisions.clone(),
            primary_topics: vec![],
            tags: vec![],
            involved_agents: vec![agent_label.to_string()],
            important_paths: vec![],
            temporal_keywords: vec![],
            source_session_id: None,
            concept_ids: session_concept_ids.clone(),
            memory_ids: memory_ids.clone(),
            created_at: chrono::Utc::now(),
        };
        match store.create_episode(episode) {
            Ok(episode_id) => {
                for cid in &session_concept_ids {
                    let _ = store.conn().execute(
                        "UPDATE concepts SET last_episode_id = ?1 WHERE id = ?2",
                        rusqlite::params![episode_id, cid],
                    );
                    let cutoff = (chrono::Utc::now() - chrono::Duration::hours(24)).to_rfc3339();
                    let _ = store.conn().execute(
                        "UPDATE concept_revisions SET episode_id = ?1 WHERE concept_id = ?2 AND episode_id IS NULL AND created_at >= ?3",
                        rusqlite::params![episode_id, cid, cutoff],
                    );
                }
            }
            Err(e) => tracing::warn!("failed to create episode: {e}"),
        }

        if let Err(e) = store_episode_concept(&store, ep) {
            tracing::warn!("failed to store episode concept: {e}");
        }
    }

    Ok((
        mem_count,
        (kg_report.concepts_added + kg_report.concepts_refined) as u32,
        kg_report.links_added as u32,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extract::hooks::working_set::{load_always_on_index, load_working_set};
    use crate::store::SqliteStore;
    use crate::types::traits::MemoryStore;
    use crate::types::{Importance, MemoryLayer, MemoryStatus, MemoryTier, Source};

    fn test_config(name: &str) -> ReinConfig {
        let mut config = ReinConfig::default();
        let stamp = chrono::Utc::now().timestamp_nanos_opt().unwrap_or_default();
        let base = std::env::temp_dir().join(format!("rein-persist-{name}-{stamp}"));
        std::fs::create_dir_all(&base).unwrap();
        config.database.path = base.join("memories.db").display().to_string();
        config.hooks.buffer_dir = base.join("buffers").display().to_string();
        config
    }

    fn extracted_memory(topic: &str, summary: &str, content: &str) -> ExtractedMemory {
        ExtractedMemory {
            topic: topic.to_string(),
            summary: summary.to_string(),
            content: content.to_string(),
            keywords: vec![],
            importance: "high".to_string(),
            should_store: true,
            quality_confidence: 0.9,
        }
    }

    fn stored_memory(topic: &str, summary: &str, content: &str) -> crate::types::Memory {
        crate::types::Memory {
            id: ulid::Ulid::new().to_string(),
            layer: MemoryLayer::LTM,
            topic: topic.to_string(),
            summary: summary.to_string(),
            content: content.to_string(),
            keywords: vec![],
            importance: Importance::High,
            source: Source::Hook,
            strength: 0.9,
            decay_lambda: 0.06,
            access_count: 0,
            superseded_by: None,
            canonical_id: None,
            support_count: 1,
            merge_count: 0,
            dedup_confidence: 0.9,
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
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
            last_accessed: chrono::Utc::now(),
        }
    }

    #[test]
    fn current_topic_memories_excludes_superseded_and_keeps_updated() {
        let store = SqliteStore::in_memory().unwrap();

        let active_id = store
            .store(stored_memory(
                "docker",
                "active memory",
                "Current canonical docker note",
            ))
            .unwrap();
        let mut active = store.get(&active_id).unwrap();
        active.summary = "updated summary".to_string();
        store.update(&active).unwrap();

        let loser_id = store
            .store(stored_memory(
                "docker",
                "duplicate memory",
                "Current canonical docker note",
            ))
            .unwrap();
        let winner_id = store
            .store(stored_memory(
                "docker",
                "winner memory",
                "Different docker guidance",
            ))
            .unwrap();
        store.mark_superseded(&loser_id, &winner_id).unwrap();

        let current = current_topic_memories(&store, "docker");
        assert_eq!(current.len(), 2);
        assert!(current
            .iter()
            .any(|memory| memory.status == MemoryStatus::Updated));
        assert!(current.iter().all(|memory| memory.superseded_by.is_none()));
    }

    #[test]
    fn canonical_view_novelty_ignores_superseded_duplicates() {
        let store = SqliteStore::in_memory().unwrap();

        let duplicate_id = store
            .store(stored_memory(
                "docker",
                "duplicate memory",
                "Use docker compose for local development",
            ))
            .unwrap();
        let current_id = store
            .store(stored_memory(
                "docker",
                "current memory",
                "Use docker compose for deployment docs",
            ))
            .unwrap();
        store.mark_superseded(&duplicate_id, &current_id).unwrap();

        let item = extracted_memory(
            "docker",
            "new docker note",
            "Use docker compose for local development",
        );

        let raw_memories = store.get_by_topic(&item.topic).unwrap_or_default();
        let raw_novelty = novelty_from_memories(&raw_memories, &item.content);
        let canonical_novelty =
            novelty_from_memories(&current_topic_memories(&store, &item.topic), &item.content);

        assert!(
            canonical_novelty > raw_novelty,
            "canonical view should be more novel than raw topic view"
        );
        assert!(
            canonical_novelty > 0.0,
            "canonical view should still leave room for novelty"
        );
    }

    #[test]
    fn quick_extraction_updates_surfaces_from_canonical_memories() {
        let config = test_config("quick");
        let extracted = vec![
            extracted_memory(
                "docker",
                "compose setup",
                "Use docker compose for local development and testing",
            ),
            extracted_memory(
                "docker",
                "compose setup variant",
                "Use docker compose for local development and deployment",
            ),
        ];

        let stored = process_quick_extraction(&config, extracted, "tester", false, &[]).unwrap();
        assert_eq!(stored, 2, "both extracted memories should be admitted");

        let working = load_working_set(&config);
        let always_on = load_always_on_index(&config);

        assert_eq!(
            working.len(),
            1,
            "working set should reflect one canonical memory"
        );
        assert_eq!(
            always_on.len(),
            1,
            "always-on index should reflect one canonical memory"
        );
        assert!(
            working[0].detail.contains("docker compose"),
            "surface item should be built from stored canonical content"
        );
    }

    #[test]
    fn oversized_extraction_item_is_dropped_at_admission() {
        let config = test_config("oversized");
        let store = config.open_store().unwrap();
        let max = crate::ops::handlers::memory::MAX_MEMORY_CONTENT_BYTES;

        // Multi-byte content just over the bound, next to a normal item.
        let oversized = "我们决定采用蓝绿部署。".repeat(max / 33 + 1);
        assert!(oversized.len() > max);
        let items = vec![
            extracted_memory("deploy", "oversized dump", &oversized),
            extracted_memory(
                "docker",
                "compose setup",
                "Use docker compose for local development and testing",
            ),
        ];

        let stats = store_extracted_report(&store, &config, items, "tester", false, &[]);
        assert_eq!(stats.oversized_filtered_count, 1);
        assert_eq!(stats.stored_count, 1, "the normal item is still admitted");
        assert_eq!(stats.store_failed_count, 0, "a size drop is not a retry");

        let largest: i64 = store
            .conn()
            .query_row(
                "SELECT MAX(LENGTH(CAST(content AS BLOB))) FROM memories",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert!(
            (largest as usize) <= max,
            "a stored memory exceeds the bound: {largest} bytes"
        );
    }

    #[test]
    fn store_extracted_report_records_agent_and_project_and_adds_no_project_keyword() {
        let store = SqliteStore::in_memory().unwrap();
        let config = ReinConfig::default();
        let item = extracted_memory(
            "docker",
            "compose setup",
            "Use docker compose for local development and testing",
        );
        let stats = store_extracted_report(
            &store,
            &config,
            vec![item],
            "codex",
            false,
            &[hook_provenance("codex", Some("github.com/acme/widgets"))],
        );
        assert_eq!(stats.stored_count, 1);
        let memory = store.get(&stats.stored_ids[0]).unwrap();
        // The search keyword is unchanged; the project is not a keyword.
        assert_eq!(
            memory
                .keywords
                .iter()
                .filter(|k| k.starts_with("agent:"))
                .collect::<Vec<_>>(),
            vec!["agent:codex"]
        );
        assert!(!memory.keywords.iter().any(|k| k.starts_with("project:")));
        let rows = store.provenance_for(&stats.stored_ids[0]).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].agent, "codex");
        assert_eq!(rows[0].project, "github.com/acme/widgets");
        assert_eq!(rows[0].origin, "hook");

        // Without a project the agent alone is recorded.
        let other = extracted_memory(
            "postgres",
            "vacuum schedule",
            "Autovacuum on the orders table runs every night at two",
        );
        let stats = store_extracted_report(
            &store,
            &config,
            vec![other],
            "Claude-Code@run1",
            false,
            &[hook_provenance("Claude-Code@run1", None)],
        );
        assert_eq!(stats.stored_count, 1);
        let memory = store.get(&stats.stored_ids[0]).unwrap();
        assert!(memory
            .keywords
            .iter()
            .any(|k| k == "agent:Claude-Code@run1"));
        assert!(!memory.keywords.iter().any(|k| k.starts_with("project:")));
        let rows = store.provenance_for(&stats.stored_ids[0]).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].agent, "claude-code");
        assert_eq!(rows[0].project, "");
        assert_eq!(rows[0].origin, "hook");
    }

    #[test]
    fn store_extracted_forwards_the_project() {
        let store = SqliteStore::in_memory().unwrap();
        let config = ReinConfig::default();
        let item = extracted_memory(
            "docker",
            "compose setup",
            "Use docker compose for local development and testing",
        );
        let (count, ids) = store_extracted(
            &store,
            &config,
            vec![item],
            "codex",
            false,
            &[hook_provenance("codex", Some("github.com/acme/widgets"))],
        );
        assert_eq!(count, 1);
        let rows = store.provenance_for(&ids[0]).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].project, "github.com/acme/widgets");
        assert_eq!(rows[0].origin, "hook");
    }

    #[test]
    fn current_topic_memories_normalizes_topic_variants() {
        let config = test_config("variant-topic");
        let _ = process_quick_extraction(
            &config,
            vec![extracted_memory(
                "docker-deployment",
                "compose setup",
                "Use docker compose for local development and testing",
            )],
            "tester",
            false,
            &[],
        )
        .unwrap();

        let store = config.open_store().unwrap();
        let current = current_topic_memories(&store, "Docker Deployment");
        assert_eq!(current.len(), 1);
        assert_eq!(current[0].topic, "docker-deployment");
    }

    #[test]
    fn adaptive_admission_threshold_varies_by_cluster_strength() {
        let store = SqliteStore::in_memory().unwrap();

        let mut strong = stored_memory("architecture", "strong", "high-signal architecture fact");
        strong.cluster_id = Some(1);
        strong.strength = 0.9;
        store.store(strong).unwrap();

        let mut weak = stored_memory("debug", "weak", "low-signal debug note");
        weak.cluster_id = Some(2);
        weak.strength = 0.2;
        store.store(weak).unwrap();

        let strong_ctx = AdmissionContext {
            cluster_id: Some(1),
            cluster_size: 1,
            cluster_avg_strength: 0.9,
            topic_memories: vec![],
            cluster_memories: vec![],
        };
        let weak_ctx = AdmissionContext {
            cluster_id: Some(2),
            cluster_size: 1,
            cluster_avg_strength: 0.2,
            topic_memories: vec![],
            cluster_memories: vec![],
        };
        let baseline = compute_admission_baseline(&store);
        let strong_threshold = adaptive_admission_threshold(&baseline, &strong_ctx);
        let weak_threshold = adaptive_admission_threshold(&baseline, &weak_ctx);

        assert!(
            strong_threshold < weak_threshold,
            "high-strength clusters should admit more easily"
        );
    }

    #[test]
    fn multi_factor_admission_uses_cluster_novelty_and_type_prior() {
        let store = SqliteStore::in_memory().unwrap();
        let mut memory = stored_memory("architecture", "existing", "durable design decision");
        memory.cluster_id = Some(3);
        memory.strength = 0.9;
        store.store(memory.clone()).unwrap();

        let item = extracted_memory("architecture", "new", "durable design decision");
        let ctx = build_admission_context(&store, "architecture");
        let score = multi_factor_admission_score(&item, &ctx);

        assert!(
            score > 0.4,
            "high-value cluster/type should keep a reasonable score"
        );
    }
}
