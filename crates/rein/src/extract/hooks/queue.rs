//! Async memory queue for record-only proxy and hooks.

use crate::config::ReinConfig;
use crate::extract::hooks::parsing::redact_secrets;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum MemoryJobMode {
    Quick,
    Full,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryJob {
    pub id: String,
    pub mode: MemoryJobMode,
    pub source: String,
    pub source_label: String,
    pub agent_label: String,
    pub is_subagent: bool,
    pub priority: u8,
    pub source_query: Option<String>,
    pub text: String,
    /// Pre-stored artifact ID — worker links it to the derived episode after extraction.
    #[serde(default)]
    pub artifact_id: Option<String>,
    /// Serialized SessionIngest JSON — lets the worker use the full report path.
    #[serde(default)]
    pub session_json: Option<String>,
    #[serde(default)]
    pub attempts: u32,
    #[serde(default)]
    pub next_attempt_at: Option<DateTime<Utc>>,
    pub created_at: String,
    /// Project the hook fired in (`extract/hooks/project.rs`). Absent on jobs
    /// queued before v1.6.0 and on jobs with no known project.
    #[serde(default)]
    pub project: Option<String>,
    /// Who the memories of this job are recorded for, when that is not the
    /// hook runtime. Absent (hook jobs, and every job queued before this
    /// field existed): `agent_label` and `project` with origin `hook`.
    /// Present: exactly these entries, so an empty list records nobody.
    /// `agent_label` stays the `agent:` search keyword either way.
    #[serde(default)]
    pub provenance: Option<Vec<crate::store::provenance::Provenance>>,
}

/// Label the ingest op queues a job under when the caller named no agent.
/// It is a search keyword only and is never recorded as a contributor.
pub const MANUAL_INGEST_LABEL: &str = "manual-ingest";

/// The contributor entries a job's memories are stored with; see
/// [`MemoryJob::provenance`].
fn job_contributors(job: &MemoryJob) -> Vec<crate::store::provenance::Provenance> {
    match &job.provenance {
        Some(entries) => entries.clone(),
        None => {
            let mut who = super::persist::hook_provenance(&job.agent_label, job.project.as_deref());
            // An ingest job queued by an older build carries the fallback
            // label in `agent_label`; nobody goes by that name.
            if job.agent_label == MANUAL_INGEST_LABEL {
                who.agent = None;
            }
            vec![who]
        }
    }
}

/// Whether two queued events would be recorded for the same contributor:
/// the same agent once the per-run suffix is dropped
/// (`collapse_agent_label`, so two runs of one subagent type match), the
/// same project (unknown matches unknown only) and the same explicit
/// contributor list. One event may stand in for another — be suppressed as
/// its duplicate, be covered by its pending job, replace it — only when
/// this holds; otherwise the second contributor would never be recorded.
fn same_attribution(
    a_label: &str,
    a_project: Option<&str>,
    a_provenance: Option<&[crate::store::provenance::Provenance]>,
    b_label: &str,
    b_project: Option<&str>,
    b_provenance: Option<&[crate::store::provenance::Provenance]>,
) -> bool {
    use crate::store::provenance::collapse_agent_label;
    collapse_agent_label(a_label) == collapse_agent_label(b_label)
        && a_project == b_project
        && a_provenance == b_provenance
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CleanupJob {
    pub id: String,
    #[serde(default)]
    pub topic: Option<String>,
    #[serde(default)]
    pub topics: Vec<String>,
    #[serde(default)]
    pub pattern: Option<String>,
    #[serde(default)]
    pub all: bool,
    #[serde(default)]
    pub exact_topics: bool,
    #[serde(default)]
    pub dry_run: bool,
    #[serde(default)]
    pub attempts: u32,
    #[serde(default)]
    pub next_attempt_at: Option<DateTime<Utc>>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DedupJob {
    pub id: String,
    pub existing_id: String,
    pub new_id: String,
    #[serde(default)]
    pub lexical_score: Option<f32>,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub attempts: u32,
    #[serde(default)]
    pub next_attempt_at: Option<DateTime<Utc>>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MergeRefinementJob {
    pub id: String,
    /// ID of the winner memory whose merged content should be refined.
    pub winner_id: String,
    #[serde(default)]
    pub attempts: u32,
    #[serde(default)]
    pub next_attempt_at: Option<DateTime<Utc>>,
    pub created_at: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WorkerStats {
    pub processed: u64,
    pub requeued: u64,
    pub dead_lettered: u64,
    pub suppressed_duplicates: u64,
    pub last_run_at: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct QueueDiagnostics {
    pub pending: usize,
    pub inflight: usize,
    pub dead_letters: usize,
    pub stats: WorkerStats,
    pub issues: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct QueueGroupDiagnostics {
    pub memory: QueueDiagnostics,
    pub cleanup: QueueDiagnostics,
    pub dedup: QueueDiagnostics,
    pub merge_refinement: QueueDiagnostics,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RecentEventEntry {
    fingerprint: String,
    /// v0.37 hook-dup fix: sha256 of the FULL normalized event text (not the
    /// 2000-char preview `fingerprint`). Used for the cross-run (same contributor) exact
    /// duplicate check so a shared preamble with a differing tail cannot
    /// false-suppress a distinct event. `#[serde(default)]` → legacy cache
    /// rows deserialize to "" and never cross-match.
    #[serde(default)]
    full_fingerprint: String,
    /// v0.37 hook-dup fix: whether the event was queued as a Full extraction.
    /// The exact-duplicate path must NOT let an incoming Full job
    /// be suppressed by a stored Quick one (Full is higher fidelity), mirroring
    /// the pending-queue Full-over-Quick exception. `#[serde(default)]` → legacy
    /// rows default to `false` (Quick), which only ever loosens suppression.
    #[serde(default)]
    is_full: bool,
    /// 2026-10 audit U09-02: sha256 of the LAST 2000 normalized chars. Two
    /// long events sharing the 2000-char preview but ending differently
    /// (same diagnostic preamble, different conclusion, equal length) were
    /// suppressed as duplicates because only the preview was compared. A
    /// differing tail proves distinct content. `#[serde(default)]` → legacy
    /// rows are "" and never block suppression.
    #[serde(default)]
    tail_fingerprint: String,
    /// v1.2 audit F2: char count of the FULL normalized event text. Lets the
    /// suppressor distinguish "same event re-captured" (suppress) from "the
    /// same growing document, now longer" (prefix EXTENSION — new content the
    /// earlier capture never saw). `#[serde(default)]` → legacy rows are 0 =
    /// unknown, which disables extension detection (falls back to suppress —
    /// the pre-v1.2 behavior).
    #[serde(default)]
    normalized_len: usize,
    preview: String,
    agent_label: String,
    /// Project the event fired in. `#[serde(default)]` → cache rows written
    /// before the project was recorded read as unknown.
    #[serde(default)]
    project: Option<String>,
    /// The job's explicit contributor list ([`MemoryJob::provenance`]);
    /// absent for hook events and for older cache rows.
    #[serde(default)]
    provenance: Option<Vec<crate::store::provenance::Provenance>>,
    created_at: DateTime<Utc>,
}

/// v1.2 audit F2: tri-state verdict from the recent-events suppressor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SuppressVerdict {
    /// No recent match — proceed to normal enqueue.
    New,
    /// Re-capture of already-seen content — drop.
    Duplicate,
    /// Prefix-extension of recently-seen content (e.g. the per-turn Stop
    /// firing re-rendering a GROWING session transcript): the tail is new
    /// information the earlier capture never had, so it must not be dropped —
    /// but per-turn re-extraction of the whole transcript would be O(N²)
    /// LLM cost. The enqueue path resolves this by REPLACING a still-pending
    /// matching job with the longer snapshot (one job per drain cycle, always
    /// the latest), enqueueing fresh only when nothing is pending.
    Extension,
}

/// v1.2 audit F2/F3: what actually happened to an enqueue request. `Err` from
/// the queue fns still means I/O failure; this is the Ok-payload so callers
/// (hook_post's flushed-content ledger in particular) can distinguish
/// "content WILL be extracted" from "content was dropped as a duplicate" —
/// recording dropped content in the ledger would let hook_stop strip turns
/// that were never extracted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnqueueOutcome {
    /// A new job was appended to the queue.
    Enqueued,
    /// A still-pending job for the same growing document was replaced with
    /// this longer snapshot.
    Replaced,
    /// codex remediation R8 P2: a SIMILAR (≥0.85 on the 500-char preview)
    /// job is already pending — the content is on a path to extraction via
    /// that job, so this is not a drop. Distinct from `Enqueued`/`Replaced`
    /// because the pending job's text is NOT byte-identical to ours:
    /// hook_post must record the flush marker (a mid-session pass covers
    /// this content) but must NOT ledger-record our exact lines (the
    /// pending job may never extract them verbatim — same false-ledger
    /// hazard as audit F3).
    CoveredByPending,
    /// Dropped as a duplicate (recent-events match).
    SuppressedDuplicate,
}

impl EnqueueOutcome {
    /// True when the submitted content is on a path to extraction.
    pub fn accepted(self) -> bool {
        !matches!(self, EnqueueOutcome::SuppressedDuplicate)
    }

    /// True when the QUEUED text is byte-identical to (or a strict extension
    /// of) the submitted content — the only cases where ledger-recording the
    /// submitted lines as "flushed" is sound.
    pub fn carries_exact_content(self) -> bool {
        matches!(self, EnqueueOutcome::Enqueued | EnqueueOutcome::Replaced)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct RecentEventState {
    #[serde(default)]
    items: Vec<RecentEventEntry>,
}

/// Queue a memory job with optional session metadata for artifact-episode linking.
pub fn queue_memory_job_with_session(
    config: &ReinConfig,
    mode: MemoryJobMode,
    source: &str,
    source_label: &str,
    agent_label: String,
    is_subagent: bool,
    priority: u8,
    source_query: Option<String>,
    text: String,
    artifact_id: Option<String>,
    session_json: Option<String>,
    project: Option<String>,
) -> anyhow::Result<EnqueueOutcome> {
    _queue_memory_job(
        config,
        mode,
        source,
        source_label,
        agent_label,
        is_subagent,
        priority,
        source_query,
        text,
        artifact_id,
        session_json,
        project,
        None,
    )
}

/// Queue a memory job whose contributors were established by the caller of
/// this function rather than by the hook runtime: `contributors` is exactly
/// what `memory_provenance` records for the job's memories (an empty list
/// records nobody). `agent_label` is still the `agent:` search keyword.
pub fn queue_memory_job_attributed(
    config: &ReinConfig,
    mode: MemoryJobMode,
    source: &str,
    source_label: &str,
    agent_label: String,
    is_subagent: bool,
    priority: u8,
    source_query: Option<String>,
    text: String,
    artifact_id: Option<String>,
    session_json: Option<String>,
    contributors: Vec<crate::store::provenance::Provenance>,
) -> anyhow::Result<EnqueueOutcome> {
    _queue_memory_job(
        config,
        mode,
        source,
        source_label,
        agent_label,
        is_subagent,
        priority,
        source_query,
        text,
        artifact_id,
        session_json,
        None,
        Some(contributors),
    )
}

pub fn queue_memory_job(
    config: &ReinConfig,
    mode: MemoryJobMode,
    source: &str,
    source_label: &str,
    agent_label: String,
    is_subagent: bool,
    priority: u8,
    source_query: Option<String>,
    text: String,
    project: Option<String>,
) -> anyhow::Result<EnqueueOutcome> {
    _queue_memory_job(
        config,
        mode,
        source,
        source_label,
        agent_label,
        is_subagent,
        priority,
        source_query,
        text,
        None,
        None,
        project,
        None,
    )
}

fn _queue_memory_job(
    config: &ReinConfig,
    mode: MemoryJobMode,
    source: &str,
    source_label: &str,
    agent_label: String,
    is_subagent: bool,
    priority: u8,
    source_query: Option<String>,
    text: String,
    artifact_id: Option<String>,
    session_json: Option<String>,
    project: Option<String>,
    provenance: Option<Vec<crate::store::provenance::Provenance>>,
) -> anyhow::Result<EnqueueOutcome> {
    let text = redact_secrets(&text);
    let source_query = source_query.map(|q| redact_secrets(&q));
    if text.trim().is_empty() {
        // Nothing extractable was submitted; treat as suppressed so callers
        // never ledger-record empty content.
        return Ok(EnqueueOutcome::SuppressedDuplicate);
    }
    append_raw_archive(
        config,
        mode.clone(),
        source,
        source_label,
        &agent_label,
        is_subagent,
        priority,
        source_query.as_deref(),
        &text,
    )?;
    let path = queue_path(config);
    with_advisory_lock(&lock_path(config), true, || {
        let verdict = suppress_duplicate_event(
            config,
            source,
            &agent_label,
            project.as_deref(),
            provenance.as_deref(),
            is_subagent,
            matches!(mode, MemoryJobMode::Full),
            source_query.as_deref(),
            &text,
        )?;
        if verdict == SuppressVerdict::Duplicate {
            let mut stats = load_worker_stats(config);
            stats.suppressed_duplicates += 1;
            let _ = save_worker_stats(config, &stats);
            return Ok(EnqueueOutcome::SuppressedDuplicate);
        }

        // v1.2 audit F2: a prefix EXTENSION of recently-seen content (the
        // per-turn Stop firing re-rendering a growing transcript) carries new
        // tail information and must not be dropped — but re-extracting the
        // full document once per turn would be O(N²) LLM cost. Resolve by
        // REPLACING a still-pending job for the same document with the longer
        // snapshot: one job per drain cycle, always the latest content at
        // drain time. When nothing matching is pending (already drained),
        // fall through and enqueue fresh — it then absorbs further
        // extensions itself until the next drain.
        if verdict == SuppressVerdict::Extension {
            if let Some(replaced) = try_replace_pending_extension(
                &path,
                &agent_label,
                source,
                &text,
                &mode,
                &artifact_id,
                &session_json,
                project.as_deref(),
                provenance.as_deref(),
            )? {
                return Ok(replaced);
            }
        } else {
            // Pending-queue similarity check (prevents cross-session
            // duplicates that fall outside fingerprint_window_ms). Skipped
            // for extensions: a growing document is ~identical to its own
            // pending predecessor in the first 500 chars by construction,
            // and the precise prefix scan above already ran.
            let preview: String = text.chars().take(500).collect();
            let is_full = matches!(mode, MemoryJobMode::Full);
            let queue_content = std::fs::read_to_string(&path).unwrap_or_default();
            for line in queue_content.lines().rev().take(50) {
                if let Ok(existing) = serde_json::from_str::<MemoryJob>(line) {
                    // Don't suppress a Full job if existing is Quick.
                    if is_full && matches!(existing.mode, MemoryJobMode::Quick) {
                        continue;
                    }
                    // A pending job stands in for this event only when it
                    // would be attributed the same way.
                    if !same_attribution(
                        &existing.agent_label,
                        existing.project.as_deref(),
                        existing.provenance.as_deref(),
                        &agent_label,
                        project.as_deref(),
                        provenance.as_deref(),
                    ) {
                        continue;
                    }
                    if crate::extract::similarity(
                        &preview,
                        &existing.text.chars().take(500).collect::<String>(),
                    ) > 0.85
                    {
                        // Already queued with same or higher fidelity — the
                        // content reaches extraction via the pending job
                        // (codex R8 P2: NOT a drop, but also not exact).
                        return Ok(EnqueueOutcome::CoveredByPending);
                    }
                }
            }
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let job = MemoryJob {
            id: ulid::Ulid::new().to_string(),
            mode,
            source: source.to_string(),
            source_label: source_label.to_string(),
            agent_label,
            is_subagent,
            priority,
            source_query,
            text,
            artifact_id,
            session_json,
            attempts: 0,
            next_attempt_at: None,
            created_at: Utc::now().to_rfc3339(),
            project,
            provenance,
        };
        append_jsonl(&path, &serde_json::to_string(&job)?)?;
        Ok(EnqueueOutcome::Enqueued)
    })
}

/// v1.2 audit F2: replace a still-pending job that the incoming text strictly
/// extends (same source and same attribution, pending text is a byte prefix of
/// the incoming text — the growing-transcript shape). Keeps the pending job's
/// queue position, id and project but swaps in the longer text, the latest
/// artifact id and session payload, and resets the retry counters (the
/// content changed). A pending job from another project, or one whose
/// project is unknown when the incoming one is known (and the reverse), is
/// never replaced. Returns Ok(None) when nothing pending matches. Caller
/// holds the queue advisory lock.
#[allow(clippy::too_many_arguments)]
fn try_replace_pending_extension(
    path: &std::path::Path,
    agent_label: &str,
    source: &str,
    text: &str,
    mode: &MemoryJobMode,
    artifact_id: &Option<String>,
    session_json: &Option<String>,
    project: Option<&str>,
    provenance: Option<&[crate::store::provenance::Provenance]>,
) -> anyhow::Result<Option<EnqueueOutcome>> {
    let queue_content = std::fs::read_to_string(path).unwrap_or_default();
    if queue_content.is_empty() {
        return Ok(None);
    }
    let mut lines: Vec<String> = queue_content.lines().map(|l| l.to_string()).collect();
    let mut replaced_at: Option<usize> = None;
    // Scan newest-first: the most recent pending snapshot is the one this
    // extension grew from.
    for idx in (0..lines.len()).rev() {
        let Ok(existing) = serde_json::from_str::<MemoryJob>(&lines[idx]) else {
            continue;
        };
        if existing.source != source
            || !same_attribution(
                &existing.agent_label,
                existing.project.as_deref(),
                existing.provenance.as_deref(),
                agent_label,
                project,
                provenance,
            )
        {
            continue;
        }
        if existing.text.len() < text.len() && text.starts_with(&existing.text) {
            let mut updated = existing;
            updated.mode = mode.clone();
            updated.text = text.to_string();
            updated.artifact_id = artifact_id.clone();
            updated.session_json = session_json.clone();
            updated.attempts = 0;
            updated.next_attempt_at = None;
            lines[idx] = serde_json::to_string(&updated)?;
            replaced_at = Some(idx);
            break;
        }
    }
    let Some(_) = replaced_at else {
        return Ok(None);
    };
    // Atomic rewrite (tmp + rename), mirroring save_recent_events.
    let tmp = path.with_extension("tmp-replace");
    std::fs::write(&tmp, lines.join("\n") + "\n")?;
    // codex R13 P2: the rename replaces the destination INODE — carry the
    // existing queue file's permissions onto the tmp so a restrictive mode
    // (e.g. 0600 from a prior umask) is never silently loosened to the
    // current process umask on queued memory text.
    #[cfg(unix)]
    if let Ok(meta) = std::fs::metadata(path) {
        let _ = std::fs::set_permissions(&tmp, meta.permissions());
    }
    // codex R5 P2: Windows rename fails when the destination exists — and in
    // this path it exists by definition. Best-effort remove first (same
    // pattern as the warmup staging swap); Unix rename overwrites atomically
    // and skips this.
    #[cfg(windows)]
    {
        let _ = std::fs::remove_file(path);
    }
    std::fs::rename(&tmp, path)?;
    Ok(Some(EnqueueOutcome::Replaced))
}

/// Unconditional worker-process spawn — no env guard, no cooldown. Used by
/// `drain_memory_queue` to chain a SUCCESSOR worker when it exits on the
/// per-run cap with work still pending (codex remediation R3 P2: the hooks
/// that enqueued during the drain already consumed their spawn attempts
/// against the held drain lock / cooldown, so without a successor the tail
/// sits until an unrelated future enqueue). Touches the spawn marker so the
/// normal cooldown accounting still sees the spawn.
fn spawn_worker_process(config: &ReinConfig) {
    let _ = touch_spawn_marker(config);
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("worker")
        .arg("memory")
        .env("REIN_MEMORY_WORKER", "1")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    let _ = cmd.spawn();
}

pub fn spawn_memory_worker(config: &ReinConfig) {
    if std::env::var("REIN_MEMORY_WORKER").as_deref() == Ok("1") {
        return;
    }
    if !should_spawn_worker(
        &spawn_marker_path(config),
        config.async_memory.spawn_cooldown_ms,
    ) {
        return;
    }
    // Touch spawn marker BEFORE spawning to close TOCTOU race window where two
    // concurrent hook invocations both see the cooldown as expired.
    // (Marker touch happens inside spawn_worker_process.)
    spawn_worker_process(config);
}

pub(crate) fn collect_queue_diagnostics(config: &ReinConfig) -> QueueGroupDiagnostics {
    let (memory_pending, memory_pending_issue) =
        diagnostic_count(&queue_path(config), "memory_queue");
    let (memory_inflight, memory_inflight_issue) =
        diagnostic_count(&inflight_path(config), "memory_queue_inflight");
    let (memory_dead, memory_dead_issue) =
        diagnostic_count(&dead_letter_path(config), "memory_queue_dead");
    let (memory_stats, memory_stats_issue) =
        diagnostic_stats(&stats_path(config), "memory_worker_stats");

    let (cleanup_pending, cleanup_pending_issue) =
        diagnostic_count(&cleanup_queue_path(config), "cleanup_queue");
    let (cleanup_inflight, cleanup_inflight_issue) =
        diagnostic_count(&cleanup_inflight_path(config), "cleanup_queue_inflight");
    let (cleanup_dead, cleanup_dead_issue) =
        diagnostic_count(&cleanup_dead_letter_path(config), "cleanup_queue_dead");
    let (cleanup_stats, cleanup_stats_issue) =
        diagnostic_stats(&cleanup_stats_path(config), "cleanup_worker_stats");

    let (dedup_pending, dedup_pending_issue) =
        diagnostic_count(&dedup_queue_path(config), "dedup_queue");
    let (dedup_inflight, dedup_inflight_issue) =
        diagnostic_count(&dedup_inflight_path(config), "dedup_queue_inflight");
    let (dedup_dead, dedup_dead_issue) =
        diagnostic_count(&dedup_dead_letter_path(config), "dedup_queue_dead");
    let (dedup_stats, dedup_stats_issue) =
        diagnostic_stats(&dedup_stats_path(config), "dedup_worker_stats");

    QueueGroupDiagnostics {
        memory: QueueDiagnostics {
            pending: memory_pending,
            inflight: memory_inflight,
            dead_letters: memory_dead,
            stats: memory_stats,
            issues: collect_issues([
                memory_pending_issue,
                memory_inflight_issue,
                memory_dead_issue,
                memory_stats_issue,
            ]),
        },
        cleanup: QueueDiagnostics {
            pending: cleanup_pending,
            inflight: cleanup_inflight,
            dead_letters: cleanup_dead,
            stats: cleanup_stats,
            issues: collect_issues([
                cleanup_pending_issue,
                cleanup_inflight_issue,
                cleanup_dead_issue,
                cleanup_stats_issue,
            ]),
        },
        dedup: QueueDiagnostics {
            pending: dedup_pending,
            inflight: dedup_inflight,
            dead_letters: dedup_dead,
            stats: dedup_stats,
            issues: collect_issues([
                dedup_pending_issue,
                dedup_inflight_issue,
                dedup_dead_issue,
                dedup_stats_issue,
            ]),
        },
        merge_refinement: {
            let (mr_pending, mr_pending_issue) = diagnostic_count(
                &merge_refinement_queue_path(config),
                "merge_refinement_queue",
            );
            let (mr_inflight, mr_inflight_issue) = diagnostic_count(
                &merge_refinement_inflight_path(config),
                "merge_refinement_queue_inflight",
            );
            let (mr_dead, mr_dead_issue) = diagnostic_count(
                &merge_refinement_dead_letter_path(config),
                "merge_refinement_queue_dead",
            );
            let (mr_stats, mr_stats_issue) = diagnostic_stats(
                &merge_refinement_stats_path(config),
                "merge_refinement_worker_stats",
            );
            QueueDiagnostics {
                pending: mr_pending,
                inflight: mr_inflight,
                dead_letters: mr_dead,
                stats: mr_stats,
                issues: collect_issues([
                    mr_pending_issue,
                    mr_inflight_issue,
                    mr_dead_issue,
                    mr_stats_issue,
                ]),
            }
        },
    }
}

pub fn queue_cleanup_job(
    config: &ReinConfig,
    topic: Option<String>,
    topics: Vec<String>,
    pattern: Option<String>,
    all: bool,
    exact_topics: bool,
    dry_run: bool,
) -> anyhow::Result<String> {
    let job = CleanupJob {
        id: ulid::Ulid::new().to_string(),
        topic,
        topics,
        pattern,
        all,
        exact_topics,
        dry_run,
        attempts: 0,
        next_attempt_at: None,
        created_at: Utc::now().to_rfc3339(),
    };

    let fingerprint = cleanup_job_fingerprint(&job);
    let path = cleanup_queue_path(config);
    let inflight = cleanup_inflight_path(config);
    with_advisory_lock(&cleanup_lock_path(config), true, || {
        for queued in read_cleanup_jobs(&path)
            .into_iter()
            .chain(read_cleanup_jobs(&inflight))
        {
            if cleanup_job_fingerprint(&queued) == fingerprint {
                return Ok(queued.id);
            }
        }
        append_jsonl(&path, &serde_json::to_string(&job)?)?;
        Ok(job.id.clone())
    })
}

pub fn spawn_cleanup_worker(config: &ReinConfig) {
    if std::env::var("REIN_CLEANUP_WORKER").as_deref() == Ok("1") {
        return;
    }
    if !should_spawn_worker(
        &cleanup_spawn_marker_path(config),
        config.async_memory.spawn_cooldown_ms,
    ) {
        return;
    }
    // Touch marker BEFORE spawning to close TOCTOU race window
    let _ = touch_worker_marker(&cleanup_spawn_marker_path(config));
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("worker")
        .arg("cleanup-queue")
        .env("REIN_CLEANUP_WORKER", "1")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    let _ = cmd.spawn();
}

pub fn queue_dedup_job(
    config: &ReinConfig,
    existing_id: String,
    new_id: String,
    lexical_score: Option<f32>,
    reason: impl Into<String>,
) -> anyhow::Result<String> {
    let job = DedupJob {
        id: ulid::Ulid::new().to_string(),
        existing_id,
        new_id,
        lexical_score,
        reason: reason.into(),
        attempts: 0,
        next_attempt_at: None,
        created_at: Utc::now().to_rfc3339(),
    };

    let fingerprint = dedup_job_fingerprint(&job);
    let path = dedup_queue_path(config);
    let inflight = dedup_inflight_path(config);
    with_advisory_lock(&dedup_lock_path(config), true, || {
        for queued in read_dedup_jobs(&path)
            .into_iter()
            .chain(read_dedup_jobs(&inflight))
        {
            if dedup_job_fingerprint(&queued) == fingerprint {
                return Ok(queued.id);
            }
        }
        append_jsonl(&path, &serde_json::to_string(&job)?)?;
        Ok(job.id.clone())
    })
}

pub fn spawn_dedup_worker(config: &ReinConfig) {
    if std::env::var("REIN_DEDUP_WORKER").as_deref() == Ok("1") {
        return;
    }
    if !should_spawn_worker(
        &dedup_spawn_marker_path(config),
        config.async_memory.spawn_cooldown_ms,
    ) {
        return;
    }
    // Touch marker BEFORE spawning to close TOCTOU race window
    let _ = touch_worker_marker(&dedup_spawn_marker_path(config));
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("worker")
        .arg("dedup-queue")
        .env("REIN_DEDUP_WORKER", "1")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    let _ = cmd.spawn();
}

// ---------------------------------------------------------------------------
// Merge-refinement queue
// ---------------------------------------------------------------------------

/// Queue an async LLM synthesis pass on a winner memory after a merge.
/// Fire-and-forget: errors are logged and suppressed so the hot store path is unaffected.
pub fn queue_merge_refinement_job(config: &ReinConfig, winner_id: String) {
    let job = MergeRefinementJob {
        id: ulid::Ulid::new().to_string(),
        winner_id: winner_id.clone(),
        attempts: 0,
        next_attempt_at: None,
        created_at: Utc::now().to_rfc3339(),
    };
    let path = merge_refinement_queue_path(config);
    let inflight = merge_refinement_inflight_path(config);
    let lock = merge_refinement_lock_path(config);
    let fingerprint = winner_id.clone();
    let result = with_advisory_lock(&lock, true, || {
        // Deduplicate: skip if a job for this winner_id is already pending or in-flight.
        for queued in read_merge_refinement_jobs(&path)
            .into_iter()
            .chain(read_merge_refinement_jobs(&inflight))
        {
            if queued.winner_id == fingerprint {
                return Ok(queued.id);
            }
        }
        append_jsonl(&path, &serde_json::to_string(&job)?)?;
        Ok(job.id.clone())
    });
    if let Err(e) = result {
        tracing::debug!("queue_merge_refinement_job failed for {winner_id}: {e}");
    }
    spawn_merge_refinement_worker(config);
}

pub fn spawn_merge_refinement_worker(config: &ReinConfig) {
    if std::env::var("REIN_MERGE_REFINEMENT_WORKER").as_deref() == Ok("1") {
        return;
    }
    if !should_spawn_worker(
        &merge_refinement_spawn_marker_path(config),
        config.async_memory.spawn_cooldown_ms,
    ) {
        return;
    }
    let _ = touch_worker_marker(&merge_refinement_spawn_marker_path(config));
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("worker")
        .arg("merge-refinement-queue")
        .env("REIN_MERGE_REFINEMENT_WORKER", "1")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    let _ = cmd.spawn();
}

pub async fn drain_merge_refinement_queue(config: &ReinConfig) -> anyhow::Result<u32> {
    let path = merge_refinement_queue_path(config);
    let inflight = merge_refinement_inflight_path(config);
    let lock = merge_refinement_lock_path(config);
    if let Some(parent) = lock.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let lock_file = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lock)?;
    let fd = std::os::fd::AsRawFd::as_raw_fd(&lock_file);
    let rc = unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() != Some(libc::EWOULDBLOCK) && err.raw_os_error() != Some(libc::EAGAIN)
        {
            tracing::warn!("merge_refinement flock failed: {}", err);
        }
        return Ok(0);
    }
    let result = drain_merge_refinement_queue_locked(config, &path, &inflight).await;
    let _ = unsafe { libc::flock(fd, libc::LOCK_UN) };
    drop(lock_file);
    result
}

async fn drain_merge_refinement_queue_locked(
    config: &ReinConfig,
    path: &std::path::Path,
    inflight: &std::path::Path,
) -> anyhow::Result<u32> {
    recover_inflight(path, inflight)?;
    if !path.exists() {
        return Ok(0);
    }
    let meta = std::fs::metadata(path)?;
    if meta.len() == 0 {
        return Ok(0);
    }

    std::fs::rename(path, inflight)?;
    let content = std::fs::read_to_string(inflight).unwrap_or_default();
    let jobs = content
        .lines()
        .filter_map(|line| serde_json::from_str::<MergeRefinementJob>(line).ok())
        .collect::<Vec<_>>();

    let now = Utc::now();
    let mut deferred = Vec::new();
    let mut ready = Vec::new();
    for job in jobs {
        if job.next_attempt_at.is_some_and(|ts| ts > now) {
            deferred.push(job);
        } else {
            ready.push(job);
        }
    }
    ready.sort_by(|a, b| a.created_at.cmp(&b.created_at));

    let mut processed = 0u32;
    let mut remaining = Vec::new();
    let mut stats = load_merge_refinement_worker_stats(config);

    let split_at = config.async_memory.batch_size.min(ready.len());
    let ready_tail = ready.split_off(split_at);
    let to_process = ready;

    for job in to_process {
        match process_merge_refinement_job(config, job.clone()).await {
            Ok(done) => {
                processed += done;
                stats.processed += done as u64;
            }
            Err(e) => {
                tracing::warn!("merge_refinement worker job failed: {e}");
                if job.attempts + 1 >= config.async_memory.max_retries {
                    let _ = append_merge_refinement_dead_letter(config, &job, &e.to_string());
                    stats.dead_lettered += 1;
                } else {
                    remaining.push(reschedule_merge_refinement_job(config, job));
                    stats.requeued += 1;
                }
            }
        }
    }

    remaining.extend(ready_tail);
    remaining.extend(deferred);

    if !remaining.is_empty() {
        use std::io::Write;
        let tmp_path = path.with_extension("jsonl.tmp");
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp_path)?;
        for job in &remaining {
            writeln!(file, "{}", serde_json::to_string(job)?)?;
        }
        file.sync_all()?;
        std::fs::rename(&tmp_path, path)?;
    }

    let _ = std::fs::remove_file(inflight);
    stats.last_run_at = Some(Utc::now().to_rfc3339());
    let _ = save_merge_refinement_worker_stats(config, &stats);
    Ok(processed)
}

async fn process_merge_refinement_job(
    config: &ReinConfig,
    job: MergeRefinementJob,
) -> anyhow::Result<u32> {
    use crate::types::MemoryStore as _;
    let store = config.open_store()?;
    let memory = match store.get(&job.winner_id) {
        Ok(m) => m,
        Err(_) => {
            // Memory may have been deleted — treat as success to avoid dead-letter spam.
            tracing::debug!(
                "merge_refinement: winner {} not found, skipping",
                job.winner_id
            );
            return Ok(1);
        }
    };

    // Only refine if the content actually contains merge markers.
    if !memory.content.contains("[merged") {
        return Ok(1);
    }

    let refined = crate::extract::llm::llm_refine_merged_content(config, &memory.content).await?;
    if let Some(new_content) = refined {
        if new_content == memory.content {
            return Ok(1);
        }
        // The synthesis took seconds. A merge, edit or supersession that
        // landed meanwhile holds facts and metadata this synthesis never saw,
        // and a whole-record update from the stale snapshot would erase them.
        // Re-read and compare inside BEGIN IMMEDIATE (the same lost-update
        // guard `rein_update` uses) so no writer can slip in between the
        // check and the write; on a mismatch drop the response — the newer
        // merge queued its own refinement.
        let conn = store.conn();
        conn.execute_batch("BEGIN IMMEDIATE")?;
        let applied = (|| -> anyhow::Result<bool> {
            let Ok(fresh) = store.get(&job.winner_id) else {
                return Ok(false);
            };
            if fresh.content != memory.content || fresh.updated_at != memory.updated_at {
                return Ok(false);
            }
            // Carry every CURRENT field; only the synthesized text changes.
            let mut updated = fresh;
            updated.content = new_content;
            updated.summary = updated
                .content
                .chars()
                .take(crate::types::SUMMARY_MAX_CHARS)
                .collect();
            updated.updated_at = chrono::Utc::now();
            store.update(&updated)?;
            Ok(true)
        })();
        match applied {
            Ok(true) => {
                conn.execute_batch("COMMIT")?;
                tracing::info!("merge_refinement: synthesized memory {}", job.winner_id);
            }
            Ok(false) => {
                let _ = conn.execute_batch("ROLLBACK");
                tracing::debug!(
                    "merge_refinement: winner {} changed during synthesis, skipping",
                    job.winner_id
                );
            }
            Err(e) => {
                let _ = conn.execute_batch("ROLLBACK");
                return Err(e);
            }
        }
    }
    Ok(1)
}

fn read_merge_refinement_jobs(path: &std::path::Path) -> Vec<MergeRefinementJob> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect()
}

fn reschedule_merge_refinement_job(
    config: &ReinConfig,
    mut job: MergeRefinementJob,
) -> MergeRefinementJob {
    let attempts = job.attempts + 1;
    let exp = job.attempts.min(10);
    let backoff = config
        .async_memory
        .base_backoff_ms
        .saturating_mul(2u64.saturating_pow(exp));
    job.attempts = attempts;
    job.next_attempt_at = Some(Utc::now() + chrono::Duration::milliseconds(backoff as i64));
    job
}

fn append_merge_refinement_dead_letter(
    config: &ReinConfig,
    job: &MergeRefinementJob,
    error: &str,
) -> anyhow::Result<()> {
    let entry = serde_json::json!({
        "job": job,
        "error": error,
        "failed_at": Utc::now().to_rfc3339(),
    });
    append_jsonl(
        &merge_refinement_dead_letter_path(config),
        &entry.to_string(),
    )
}

fn load_merge_refinement_worker_stats(config: &ReinConfig) -> WorkerStats {
    let path = merge_refinement_stats_path(config);
    let Ok(text) = std::fs::read_to_string(path) else {
        return WorkerStats::default();
    };
    serde_json::from_str(&text).unwrap_or_default()
}

fn save_merge_refinement_worker_stats(
    config: &ReinConfig,
    stats: &WorkerStats,
) -> anyhow::Result<()> {
    let path = merge_refinement_stats_path(config);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(stats)?)?;
    std::fs::rename(&tmp, &path)?;
    Ok(())
}

fn merge_refinement_queue_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "merge_refinement_queue")
}

fn merge_refinement_inflight_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "merge_refinement_queue_inflight")
}

fn merge_refinement_lock_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "merge_refinement_queue_lock")
}

fn merge_refinement_dead_letter_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "merge_refinement_queue_dead")
}

fn merge_refinement_stats_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "merge_refinement_worker_stats")
}

fn merge_refinement_spawn_marker_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "merge_refinement_worker_spawn")
}

pub async fn drain_memory_queue(config: &ReinConfig) -> anyhow::Result<u32> {
    let path = queue_path(config);
    let inflight = inflight_path(config);
    // v1.2 audit F5: the drain previously held the ENQUEUE lock
    // (`lock_path`) for the entire async drain — up to 32 jobs of network
    // LLM extraction — while `_queue_memory_job` takes a BLOCKING flock on
    // the same file, so every hook enqueue stalled behind the worker
    // (easily past Claude Code's 60s hook timeout). Single-drainer mutual
    // exclusion now uses a DEDICATED drain lock held across the drain; the
    // shared enqueue lock is taken only around the brief claim phase
    // (recover + rename snapshot) inside drain_memory_queue_locked.
    let lock = drain_lock_path(config);
    if let Some(parent) = lock.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let lock_file = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lock)?;
    let fd = std::os::fd::AsRawFd::as_raw_fd(&lock_file);
    let rc = unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() != Some(libc::EWOULDBLOCK) && err.raw_os_error() != Some(libc::EAGAIN)
        {
            tracing::warn!("flock failed: {}", err);
        }
        return Ok(0); // another worker is running or lock unavailable
    }

    // lock_file is held for the entire operation (including async phases).
    // The flock is advisory and process-scoped — it survives across awaits
    // because the file descriptor stays open in lock_file.
    //
    // codex v1.2 remediation R1 P1: with enqueues no longer blocked behind
    // the drain, a hook can append a job WHILE this worker is processing —
    // and that hook's spawn attempt is consumed immediately (suppressed by
    // the spawn cooldown or by this very drain lock), so without a recheck
    // the job would sit unprocessed until some future enqueue. Loop: when a
    // pass fully drained the ready set (processed < max_jobs_per_run) and
    // the queue file is non-empty again, run another pass. A pass that hit
    // the per-run cap exits as before (pre-existing batch semantics — the
    // write-back preserved the tail for the next worker), and a pass that
    // processed 0 (only deferred/future jobs remain) also exits.
    // codex remediation R3 P1: cap/liveness decisions key off JOBS CLAIMED
    // (and an explicit hit-cap signal) from each pass — `stored` counts
    // memories produced by process_job, which undercounts whenever jobs are
    // filtered/empty, and comparing it against max_jobs_per_run both
    // bypassed the LLM-job cap and mis-detected "fully drained".
    let mut total_stored: u32 = 0;
    // codex remediation R4 P2: max_jobs_per_run is a WORKER-LIFETIME budget
    // ("worker drains up to this many jobs before exiting"), enforced
    // cumulatively across every pass — including the F5/R2 re-check passes.
    // Without this, steady hook traffic kept one worker claiming fresh
    // arrivals forever instead of handing off after the run budget.
    let mut budget: usize = config.async_memory.max_jobs_per_run;
    let result = 'outer: loop {
        // Inner passes with the drain lock held; yields the last pass.
        let last_pass: DrainPass = loop {
            match drain_memory_queue_locked(config, &path, &inflight, budget).await {
                Ok(pass) => {
                    total_stored = total_stored.saturating_add(pass.stored);
                    budget = budget.saturating_sub(pass.jobs_claimed as usize);
                    if !pass.hit_cap
                        && pass.jobs_claimed > 0
                        && budget > 0
                        && queue_has_ready_job(&path)
                    {
                        continue;
                    }
                    break pass;
                }
                Err(e) => break 'outer Err(e),
            }
        };
        // Budget exhausted (or a pass left a ready tail behind): exit with
        // the tail preserved — the cap bounds THIS worker's LLM spend.
        // codex R3 P2: jobs appended during the drain consumed their spawn
        // attempts against our held lock / the cooldown, so chain an
        // unconditional successor worker (after releasing the lock) instead
        // of relying on a future enqueue.
        if last_pass.hit_cap || budget == 0 {
            let _ = unsafe { libc::flock(fd, libc::LOCK_UN) };
            // codex R9 P2: gate the successor on READY work (locked read) —
            // a budget exhausted by rescheduling failures alone leaves only
            // future-dated retries, and a successor spawned for those exits
            // immediately while its marker touch arms the cooldown against
            // the next REAL enqueue.
            // codex R5 P2: never chain a successor when the configured
            // budget is zero — max_jobs_per_run = 0 means the worker is
            // effectively disabled, and an unconditional (cooldown-free)
            // successor would spawn-loop forever on a non-empty queue.
            if config.async_memory.max_jobs_per_run > 0 && queue_has_ready_job_locked(config, &path)
            {
                spawn_worker_process(config);
            }
            break Ok(total_stored);
        }
        // codex remediation R2 P2 (+ R7 P2): the pre-release check races
        // hooks — a job appended after the inner loop's check but before our
        // LOCK_UN sees a held drain lock, its spawned worker exits, and the
        // job strands. Close the window by RELEASING first, then rechecking
        // for READY work specifically (R7: a metadata-length check spun a
        // false reclaim cycle on deferred-only queues AND missed the
        // deferred-only early exit stranding a fresh ready job): anything
        // ready appended before the recheck is visible to us (reclaim the
        // lock and run another cycle — the claim takes the entire ready
        // set, so cycles only repeat when NEW ready work keeps arriving);
        // anything appended after it finds the lock free, so its own
        // spawned worker proceeds.
        let _ = unsafe { libc::flock(fd, libc::LOCK_UN) };
        // codex R9 P2: locked read — serializes against a hook mid-append.
        if !queue_has_ready_job_locked(config, &path) {
            break Ok(total_stored);
        }
        let rc = unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            // Another worker holds the drain lock now — the pending job is
            // its to process.
            break Ok(total_stored);
        }
        // Reclaimed with the lock held — loop back for another full cycle.
    };

    // Explicitly unlock + drop (lock released when fd closes; harmless if
    // already unlocked on the no-reclaim exit paths).
    let _ = unsafe { libc::flock(fd, libc::LOCK_UN) };
    drop(lock_file);
    result
}

pub async fn drain_cleanup_queue(config: &ReinConfig) -> anyhow::Result<u32> {
    let path = cleanup_queue_path(config);
    let inflight = cleanup_inflight_path(config);
    let lock = cleanup_lock_path(config);
    if let Some(parent) = lock.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let lock_file = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lock)?;
    let fd = std::os::fd::AsRawFd::as_raw_fd(&lock_file);
    let rc = unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() != Some(libc::EWOULDBLOCK) && err.raw_os_error() != Some(libc::EAGAIN)
        {
            tracing::warn!("cleanup flock failed: {}", err);
        }
        return Ok(0);
    }

    let result = drain_cleanup_queue_locked(config, &path, &inflight).await;

    let _ = unsafe { libc::flock(fd, libc::LOCK_UN) };
    drop(lock_file);
    result
}

pub async fn drain_dedup_queue(config: &ReinConfig) -> anyhow::Result<u32> {
    let path = dedup_queue_path(config);
    let inflight = dedup_inflight_path(config);
    let lock = dedup_lock_path(config);
    if let Some(parent) = lock.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let lock_file = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lock)?;
    let fd = std::os::fd::AsRawFd::as_raw_fd(&lock_file);
    let rc = unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() != Some(libc::EWOULDBLOCK) && err.raw_os_error() != Some(libc::EAGAIN)
        {
            tracing::warn!("dedup flock failed: {}", err);
        }
        return Ok(0);
    }

    let result = drain_dedup_queue_locked(config, &path, &inflight).await;

    let _ = unsafe { libc::flock(fd, libc::LOCK_UN) };
    drop(lock_file);
    result
}

async fn drain_memory_queue_locked(
    config: &ReinConfig,
    path: &std::path::Path,
    inflight: &std::path::Path,
    max_jobs: usize,
) -> anyhow::Result<DrainPass> {
    if max_jobs == 0 {
        return Ok(DrainPass::default());
    }
    // v1.2 audit F5: claim phase under the SHARED enqueue lock (brief —
    // recover + rename snapshot + read). Enqueues only ever wait for this,
    // not for the LLM processing below.
    let content = with_advisory_lock(&lock_path(config), true, || {
        recover_inflight(path, inflight)?;
        if !path.exists() {
            return Ok(None);
        }
        let meta = std::fs::metadata(path)?;
        if meta.len() == 0 {
            return Ok(None);
        }
        std::fs::rename(path, inflight)?;
        Ok(Some(std::fs::read_to_string(inflight).unwrap_or_default()))
    })?;
    let Some(content) = content else {
        return Ok(DrainPass::default());
    };
    let jobs = content
        .lines()
        .filter_map(|line| serde_json::from_str::<MemoryJob>(line).ok())
        .collect::<Vec<_>>();

    let now = Utc::now();
    let mut deferred = Vec::new();
    let mut ready = Vec::new();
    for job in jobs {
        if job.next_attempt_at.is_some_and(|ts| ts > now) {
            deferred.push(job);
        } else {
            ready.push(job);
        }
    }
    ready.sort_by(|a, b| {
        b.priority
            .cmp(&a.priority)
            .then_with(|| a.created_at.cmp(&b.created_at))
    });

    let mut processed = 0u32;
    let mut remaining = Vec::new();
    let mut stats = load_worker_stats(config);

    // Split ready jobs: process first batch (bounded by the caller's
    // remaining worker budget — codex R4 P2), keep the rest.
    let split_at = max_jobs.min(ready.len());
    let ready_tail = ready.split_off(split_at);
    // codex remediation R3 P1: the caller's cap/liveness logic needs JOBS
    // claimed and whether the per-run cap left a ready tail behind —
    // `processed` (memories stored) is the wrong unit for both.
    let jobs_claimed = split_at as u32;
    let hit_cap = !ready_tail.is_empty();
    let to_process = ready; // first `split_at` jobs

    for job in to_process {
        match process_job(config, job.clone()).await {
            Ok(done) => {
                processed += done;
                stats.processed += done as u64;
            }
            Err(e) => {
                tracing::warn!("memory worker job failed: {e}");
                if job.attempts + 1 >= config.async_memory.max_retries {
                    let _ = append_dead_letter(config, &job, &e.to_string());
                    stats.dead_lettered += 1;
                } else {
                    remaining.push(reschedule_job(config, job));
                    stats.requeued += 1;
                }
            }
        }
    }

    // Preserve unprocessed ready jobs (already split above) and future-scheduled jobs.
    remaining.extend(ready_tail);
    remaining.extend(deferred);

    // Write remaining jobs atomically: write to temp file first, then rename.
    // This prevents partial writes from panics or crashes from corrupting the queue.
    //
    // v1.2 audit F5 follow-through: the enqueue lock is NOT held during
    // processing anymore, so jobs may have been appended to `path` while we
    // worked. The write-back must MERGE them (remaining first, then the new
    // arrivals) under the enqueue lock — a plain rename would clobber every
    // job enqueued during the drain.
    if !remaining.is_empty() {
        with_advisory_lock(&lock_path(config), true, || {
            use std::io::Write;
            let newly_enqueued = std::fs::read_to_string(path).unwrap_or_default();
            let tmp_path = path.with_extension("jsonl.tmp");
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&tmp_path)?;
            for job in &remaining {
                writeln!(file, "{}", serde_json::to_string(job)?)?;
            }
            for line in newly_enqueued.lines().filter(|l| !l.trim().is_empty()) {
                writeln!(file, "{line}")?;
            }
            file.sync_all()?;
            // codex R5 P2: hooks may have recreated `path` during processing
            // (we hold the enqueue lock now, but the file can exist) and
            // Windows rename fails onto an existing destination.
            #[cfg(windows)]
            {
                let _ = std::fs::remove_file(path);
            }
            std::fs::rename(&tmp_path, path)?;
            Ok(())
        })?;
    }

    // Safe to delete inflight now — remaining jobs are persisted in queue.
    let _ = std::fs::remove_file(inflight);
    stats.last_run_at = Some(Utc::now().to_rfc3339());
    let _ = save_worker_stats(config, &stats);
    Ok(DrainPass {
        stored: processed,
        jobs_claimed,
        hit_cap,
    })
}

async fn process_job(config: &ReinConfig, job: MemoryJob) -> anyhow::Result<u32> {
    match job.mode {
        MemoryJobMode::Quick => {
            let extracted =
                crate::extract::llm::extract_with_worker_preference(config, &job.text, 2).await;
            persist_quick_job(config, &job, extracted)
        }
        MemoryJobMode::Full => {
            // If we have a serialized SessionIngest, use the full report path
            // so artifact-episode linking and rich metadata are preserved.
            if let Some(session) = job_session(&job) {
                let result =
                    crate::extract::llm::extract_full_with_worker_preference(config, &job.text)
                        .await;
                return persist_session_job(config, &job, &session, result);
            }
            // Fallback: legacy text extraction path
            let result =
                crate::extract::llm::extract_full_with_worker_preference(config, &job.text).await;
            persist_full_job(config, &job, result)
        }
    }
}

/// The `SessionIngest` a Full job was queued with, when it has a parseable one.
fn job_session(job: &MemoryJob) -> Option<crate::types::SessionIngest> {
    serde_json::from_str(job.session_json.as_deref()?).ok()
}

// The three functions below are everything `process_job` does after the LLM
// call. They are synchronous and take the job, so the job's agent, subagent
// flag and contributors (`job_contributors`) reach persistence from one place.

fn persist_quick_job(
    config: &ReinConfig,
    job: &MemoryJob,
    extracted: Vec<crate::extract::llm::ExtractedMemory>,
) -> anyhow::Result<u32> {
    let extracted = dedup_quick(extracted, job);
    super::persist::process_quick_extraction(
        config,
        extracted,
        &job.agent_label,
        job.is_subagent,
        &job_contributors(job),
    )
}

fn persist_session_job(
    config: &ReinConfig,
    job: &MemoryJob,
    session: &crate::types::SessionIngest,
    result: crate::extract::llm::ExtractionResult,
) -> anyhow::Result<u32> {
    let mut report = crate::ops::ingest_extraction_report(
        config,
        session,
        result,
        Some(&job.agent_label),
        job.is_subagent,
        &job_contributors(job),
    )?;
    // Link pre-stored artifact to the derived episode
    if let (Some(ref artifact_id), Some(ref episode_id)) = (&job.artifact_id, &report.episode_id) {
        if let Ok(store) = config.open_store() {
            let _ = store.link_session_artifact_episode(artifact_id, episode_id);
        }
    }
    report.artifact_id = job.artifact_id.clone();
    Ok(report.memory_count)
}

fn persist_full_job(
    config: &ReinConfig,
    job: &MemoryJob,
    result: crate::extract::llm::ExtractionResult,
) -> anyhow::Result<u32> {
    let (memories, _concepts, _links) = super::persist::process_full_extraction(
        config,
        result,
        &job.agent_label,
        job.is_subagent,
        &job_contributors(job),
    )?;
    Ok(memories)
}

fn queue_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "memory_queue")
}

fn inflight_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "memory_queue_inflight")
}

fn lock_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "memory_queue_lock")
}

/// v1.2 audit F5: dedicated single-drainer lock, distinct from the enqueue
/// lock so hooks never block behind a worker's LLM processing.
fn drain_lock_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "memory_queue_drain_lock")
}

/// Result of one locked drain pass (codex remediation R3 P1): the caller's
/// cap/liveness logic needs the number of queue JOBS claimed and an explicit
/// hit-cap signal — `stored` (memories produced) undercounts whenever jobs
/// extract to nothing and must only be used for reporting.
#[derive(Debug, Default, Clone, Copy)]
struct DrainPass {
    stored: u32,
    jobs_claimed: u32,
    hit_cap: bool,
}

/// True when the queue file holds at least one job whose retry timer has
/// elapsed (codex R7 P2: liveness rechecks must distinguish READY work from
/// deferred-only backlogs — a length check both spun false reclaim cycles on
/// deferred-only queues and let a fresh ready job strand behind the
/// deferred-only early exit). Unparseable lines count as ready so corrupt
/// entries still get a pass to dead-letter them.
fn queue_has_ready_job(path: &std::path::Path) -> bool {
    let Ok(content) = std::fs::read_to_string(path) else {
        return false;
    };
    let now = Utc::now();
    content
        .lines()
        .filter(|l| !l.trim().is_empty())
        .any(|line| match serde_json::from_str::<MemoryJob>(line) {
            Ok(job) => job.next_attempt_at.is_none_or(|ts| ts <= now),
            Err(_) => true,
        })
}

/// `queue_has_ready_job` under the ENQUEUE lock (codex R9 P2): a hook holds
/// `lock_path` while creating + writing the queue file, so an unlocked read
/// can observe the file created but the JSONL line not yet written and
/// wrongly conclude "no ready work" — exactly the strand this recheck is
/// meant to close. Taking the lock serializes against in-flight appends.
fn queue_has_ready_job_locked(config: &ReinConfig, path: &std::path::Path) -> bool {
    with_advisory_lock(&lock_path(config), true, || Ok(queue_has_ready_job(path))).unwrap_or(false)
}

fn dead_letter_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "memory_queue_dead")
}

fn stats_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "memory_worker_stats")
}

fn archive_path(config: &ReinConfig) -> std::path::PathBuf {
    let date = Utc::now().format("%Y%m%d").to_string();
    project_scoped_path(config, &format!("memory_raw_{date}"))
}

fn spawn_marker_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "memory_worker_spawn")
}

fn recent_events_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "memory_recent_events")
}

fn cleanup_queue_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "cleanup_queue")
}

fn cleanup_inflight_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "cleanup_queue_inflight")
}

fn cleanup_lock_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "cleanup_queue_lock")
}

fn cleanup_dead_letter_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "cleanup_queue_dead")
}

fn cleanup_stats_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "cleanup_worker_stats")
}

fn cleanup_spawn_marker_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "cleanup_worker_spawn")
}

fn dedup_queue_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "dedup_queue")
}

fn dedup_inflight_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "dedup_queue_inflight")
}

fn dedup_lock_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "dedup_queue_lock")
}

fn dedup_dead_letter_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "dedup_queue_dead")
}

fn dedup_stats_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "dedup_worker_stats")
}

fn dedup_spawn_marker_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "dedup_worker_spawn")
}

fn project_scoped_path(config: &ReinConfig, prefix: &str) -> std::path::PathBuf {
    let base = super::buffer::resolve_buffer_dir(config);
    // Derive a short discriminator from the DB path so separate rein instances
    // (different databases) get isolated queues, while instances sharing the same
    // DB correctly share one queue.
    let db_tag = {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        config.resolve_db_path().hash(&mut h);
        format!("{:016x}", h.finish())
    };
    let queue_dir = base.join("queue").join(&db_tag);
    let _ = std::fs::create_dir_all(&queue_dir);
    queue_dir.join(format!("{prefix}.jsonl"))
}

fn count_jsonl_lines_checked(path: &std::path::Path) -> anyhow::Result<usize> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(text.lines().filter(|line| !line.trim().is_empty()).count()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(0),
        Err(e) => Err(e.into()),
    }
}

fn load_worker_stats_checked(path: &std::path::Path) -> anyhow::Result<WorkerStats> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(serde_json::from_str(&text)?),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(WorkerStats::default()),
        Err(e) => Err(e.into()),
    }
}

fn diagnostic_count(path: &std::path::Path, label: &str) -> (usize, Option<String>) {
    match count_jsonl_lines_checked(path) {
        Ok(count) => (count, None),
        Err(e) => (0, Some(format!("{label}: {e}"))),
    }
}

fn diagnostic_stats(path: &std::path::Path, label: &str) -> (WorkerStats, Option<String>) {
    match load_worker_stats_checked(path) {
        Ok(stats) => (stats, None),
        Err(e) => (WorkerStats::default(), Some(format!("{label}: {e}"))),
    }
}

fn collect_issues(entries: [Option<String>; 4]) -> Vec<String> {
    entries.into_iter().flatten().collect()
}

fn should_spawn_worker(path: &std::path::Path, cooldown_ms: u64) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return true;
    };
    let Ok(modified) = meta.modified() else {
        return true;
    };
    let modified_utc: DateTime<Utc> = modified.into();
    let elapsed = Utc::now() - modified_utc;
    elapsed.num_milliseconds() >= cooldown_ms as i64
}

fn touch_spawn_marker(config: &ReinConfig) -> anyhow::Result<()> {
    touch_worker_marker(&spawn_marker_path(config))
}

fn touch_worker_marker(path: &std::path::Path) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, Utc::now().to_rfc3339())?;
    Ok(())
}

/// Doctor repair (audit U19-01): move abandoned inflight jobs back onto their
/// queues, but only for queues whose worker is not running. Each queue's
/// single-drainer lock is tried without blocking; a held lock means the
/// inflight file belongs to a live worker mid-batch and is left alone (that
/// worker recovers its own file on its next claim, and copying it back here
/// would run every job in it twice). The memory queue's recovery additionally
/// runs under the enqueue lock, the same claim-phase protocol as
/// `drain_memory_queue_locked`. Returns `(queue, jobs recovered)` for each
/// queue that had something to recover.
pub fn recover_idle_inflight_queues(config: &ReinConfig) -> Vec<(&'static str, usize)> {
    let queues: [(
        &'static str,
        std::path::PathBuf,
        std::path::PathBuf,
        std::path::PathBuf,
        Option<std::path::PathBuf>,
    ); 4] = [
        (
            "memory",
            queue_path(config),
            inflight_path(config),
            drain_lock_path(config),
            Some(lock_path(config)),
        ),
        (
            "cleanup",
            cleanup_queue_path(config),
            cleanup_inflight_path(config),
            cleanup_lock_path(config),
            None,
        ),
        (
            "dedup",
            dedup_queue_path(config),
            dedup_inflight_path(config),
            dedup_lock_path(config),
            None,
        ),
        (
            "merge_refinement",
            merge_refinement_queue_path(config),
            merge_refinement_inflight_path(config),
            merge_refinement_lock_path(config),
            None,
        ),
    ];
    let mut recovered = Vec::new();
    for (name, queue, inflight, drain_lock, enqueue_lock) in queues {
        let outcome = with_advisory_lock(&drain_lock, false, || {
            let pending = count_queue_lines(&inflight);
            match &enqueue_lock {
                Some(lock) => {
                    with_advisory_lock(lock, true, || recover_inflight(&queue, &inflight))?
                }
                None => recover_inflight(&queue, &inflight)?,
            }
            Ok(pending)
        });
        match outcome {
            Ok(count) if count > 0 => recovered.push((name, count)),
            Ok(_) => {}
            Err(e) => tracing::debug!(
                queue = name,
                error = %e,
                "inflight recovery skipped: worker lock is held or unavailable"
            ),
        }
    }
    recovered
}

fn count_queue_lines(path: &std::path::Path) -> usize {
    std::fs::read_to_string(path)
        .map(|content| {
            content
                .lines()
                .filter(|line| !line.trim().is_empty())
                .count()
        })
        .unwrap_or(0)
}

fn recover_inflight(path: &std::path::Path, inflight: &std::path::Path) -> anyhow::Result<()> {
    // Read inflight file directly — if it doesn't exist, read_to_string returns Err
    // and we return Ok. No TOCTOU race between exists() and read().
    let content = match std::fs::read_to_string(inflight) {
        Ok(c) => c,
        Err(_) => return Ok(()), // File doesn't exist or unreadable — nothing to recover.
    };
    if !content.trim().is_empty() {
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(path)?;
        file.write_all(content.as_bytes())?;
        // fsync before deleting the inflight source: the append may only live in
        // the page cache, so a crash between write and remove would orphan the jobs.
        file.sync_all()?;
        // Also sync the directory entry so the append is durable across fs crashes.
        if let Some(parent) = path.parent() {
            if let Ok(dir) = std::fs::File::open(parent) {
                let _ = dir.sync_all();
            }
        }
    }
    let _ = std::fs::remove_file(inflight);
    Ok(())
}

fn dedup_quick(
    items: Vec<crate::extract::llm::ExtractedMemory>,
    job: &MemoryJob,
) -> Vec<crate::extract::llm::ExtractedMemory> {
    let mut unique: Vec<crate::extract::llm::ExtractedMemory> = Vec::new();
    'outer: for item in items {
        if job.is_subagent {
            let score = crate::extract::patterns::score_sentence(&item.content)
                .max(crate::extract::patterns::score_sentence(&item.summary));
            let topic_lower = item.topic.to_lowercase();
            // High-value topics from subagents always pass (architectural decisions, etc.)
            let high_value = [
                "architecture",
                "decision",
                "design",
                "security",
                "migration",
            ]
            .iter()
            .any(|k| topic_lower.contains(k));
            // Medium-value topics get a lower bar
            let medium_value = ["debug", "config", "workflow", "deployment", "fix"]
                .iter()
                .any(|k| topic_lower.contains(k));
            if high_value {
                // Always admit high-value subagent items
            } else if medium_value {
                // Relaxed threshold for medium-value topics
                if item.quality_confidence < 0.4 && score < 3 {
                    continue;
                }
            } else {
                // Strict threshold for low-value subagent noise
                if item.quality_confidence < 0.7 && score < 4 {
                    continue;
                }
            }
        }
        for existing in &unique {
            if item.topic == existing.topic
                && (crate::extract::similarity(&item.summary, &existing.summary) > 0.82
                    || crate::extract::similarity(&item.content, &existing.content) > 0.82)
            {
                continue 'outer;
            }
        }
        unique.push(item);
    }
    unique
}

fn reschedule_job(config: &ReinConfig, mut job: MemoryJob) -> MemoryJob {
    let attempts = job.attempts + 1;
    // Cap exponent at 10 to prevent overflow (max backoff = base * 1024 ≈ 34 minutes at 2000ms base).
    let exp = job.attempts.min(10);
    let backoff = config
        .async_memory
        .base_backoff_ms
        .saturating_mul(2u64.saturating_pow(exp));
    job.attempts = attempts;
    job.next_attempt_at = Some(Utc::now() + chrono::Duration::milliseconds(backoff as i64));
    job
}

fn append_dead_letter(config: &ReinConfig, job: &MemoryJob, error: &str) -> anyhow::Result<()> {
    let path = dead_letter_path(config);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(path)?;
    let payload = serde_json::json!({
        "job": job,
        "error": error,
        "failed_at": Utc::now().to_rfc3339(),
    });
    writeln!(file, "{}", serde_json::to_string(&payload)?)?;
    Ok(())
}

fn append_cleanup_dead_letter(
    config: &ReinConfig,
    job: &CleanupJob,
    error: &str,
) -> anyhow::Result<()> {
    let path = cleanup_dead_letter_path(config);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(path)?;
    let payload = serde_json::json!({
        "job": job,
        "error": error,
        "failed_at": Utc::now().to_rfc3339(),
    });
    writeln!(file, "{}", serde_json::to_string(&payload)?)?;
    Ok(())
}

fn append_dedup_dead_letter(
    config: &ReinConfig,
    job: &DedupJob,
    error: &str,
) -> anyhow::Result<()> {
    let path = dedup_dead_letter_path(config);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(path)?;
    let payload = serde_json::json!({
        "job": job,
        "error": error,
        "failed_at": Utc::now().to_rfc3339(),
    });
    writeln!(file, "{}", serde_json::to_string(&payload)?)?;
    Ok(())
}

fn load_worker_stats(config: &ReinConfig) -> WorkerStats {
    let path = stats_path(config);
    let Ok(text) = std::fs::read_to_string(path) else {
        return WorkerStats::default();
    };
    serde_json::from_str(&text).unwrap_or_default()
}

fn load_cleanup_worker_stats(config: &ReinConfig) -> WorkerStats {
    let path = cleanup_stats_path(config);
    let Ok(text) = std::fs::read_to_string(path) else {
        return WorkerStats::default();
    };
    serde_json::from_str(&text).unwrap_or_default()
}

fn load_dedup_worker_stats(config: &ReinConfig) -> WorkerStats {
    let path = dedup_stats_path(config);
    let Ok(text) = std::fs::read_to_string(path) else {
        return WorkerStats::default();
    };
    serde_json::from_str(&text).unwrap_or_default()
}

fn save_worker_stats(config: &ReinConfig, stats: &WorkerStats) -> anyhow::Result<()> {
    let path = stats_path(config);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    // Atomic write: write to temp file then rename (prevents corruption on crash)
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(stats)?)?;
    std::fs::rename(&tmp, &path)?;
    Ok(())
}

fn save_cleanup_worker_stats(config: &ReinConfig, stats: &WorkerStats) -> anyhow::Result<()> {
    let path = cleanup_stats_path(config);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(stats)?)?;
    std::fs::rename(&tmp, &path)?;
    Ok(())
}

fn save_dedup_worker_stats(config: &ReinConfig, stats: &WorkerStats) -> anyhow::Result<()> {
    let path = dedup_stats_path(config);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(stats)?)?;
    std::fs::rename(&tmp, &path)?;
    Ok(())
}

async fn drain_cleanup_queue_locked(
    config: &ReinConfig,
    path: &std::path::Path,
    inflight: &std::path::Path,
) -> anyhow::Result<u32> {
    recover_inflight(path, inflight)?;

    if !path.exists() {
        return Ok(0);
    }
    let meta = std::fs::metadata(path)?;
    if meta.len() == 0 {
        return Ok(0);
    }

    std::fs::rename(path, inflight)?;
    let content = std::fs::read_to_string(inflight).unwrap_or_default();
    let jobs = content
        .lines()
        .filter_map(|line| serde_json::from_str::<CleanupJob>(line).ok())
        .collect::<Vec<_>>();

    let now = Utc::now();
    let mut deferred = Vec::new();
    let mut ready = Vec::new();
    for job in jobs {
        if job.next_attempt_at.is_some_and(|ts| ts > now) {
            deferred.push(job);
        } else {
            ready.push(job);
        }
    }
    ready.sort_by(|a, b| a.created_at.cmp(&b.created_at));

    let mut processed = 0u32;
    let mut remaining = Vec::new();
    let mut stats = load_cleanup_worker_stats(config);

    let split_at = config.async_memory.batch_size.min(ready.len());
    let ready_tail = ready.split_off(split_at);
    let to_process = ready;

    for job in to_process {
        match process_cleanup_job(config, job.clone()).await {
            Ok(done) => {
                processed += done;
                stats.processed += done as u64;
            }
            Err(e) => {
                tracing::warn!("cleanup worker job failed: {e}");
                if job.attempts + 1 >= config.async_memory.max_retries {
                    let _ = append_cleanup_dead_letter(config, &job, &e.to_string());
                    stats.dead_lettered += 1;
                } else {
                    remaining.push(reschedule_cleanup_job(config, job));
                    stats.requeued += 1;
                }
            }
        }
    }

    remaining.extend(ready_tail);
    remaining.extend(deferred);

    if !remaining.is_empty() {
        use std::io::Write;
        let tmp_path = path.with_extension("jsonl.tmp");
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp_path)?;
        for job in &remaining {
            writeln!(file, "{}", serde_json::to_string(job)?)?;
        }
        file.sync_all()?;
        std::fs::rename(&tmp_path, path)?;
    }

    let _ = std::fs::remove_file(inflight);
    stats.last_run_at = Some(Utc::now().to_rfc3339());
    let _ = save_cleanup_worker_stats(config, &stats);
    Ok(processed)
}

async fn process_cleanup_job(config: &ReinConfig, job: CleanupJob) -> anyhow::Result<u32> {
    let store = config.open_store()?;
    let scope_all =
        job.all || (job.topic.is_none() && job.topics.is_empty() && job.pattern.is_none());
    let merge_variants = !job.exact_topics;
    let groups = crate::ops::resolve_topic_groups(
        &store,
        job.topic.as_deref(),
        &job.topics,
        job.pattern.as_deref(),
        scope_all,
        merge_variants,
    )?;
    if groups.is_empty() {
        tracing::info!(
            "cleanup worker: no topics matched for queued job {}",
            job.id
        );
        return Ok(1);
    }

    let report =
        crate::ops::run_cleanup_async(&store, config, &groups, merge_variants, job.dry_run).await?;
    tracing::info!(
        "cleanup worker: job {} finished; groups={}, skipped_llm_error={}, memories={}, dedup_removed={}/{}",
        job.id,
        report.consolidation.groups_processed,
        report.consolidation.groups_skipped_llm_error,
        report.consolidation.memories_replaced,
        report.duplicates_merged,
        report.duplicates_found
    );
    Ok(1)
}

async fn drain_dedup_queue_locked(
    config: &ReinConfig,
    path: &std::path::Path,
    inflight: &std::path::Path,
) -> anyhow::Result<u32> {
    recover_inflight(path, inflight)?;

    if !path.exists() {
        return Ok(0);
    }
    let meta = std::fs::metadata(path)?;
    if meta.len() == 0 {
        return Ok(0);
    }

    std::fs::rename(path, inflight)?;
    let content = std::fs::read_to_string(inflight).unwrap_or_default();
    let jobs = content
        .lines()
        .filter_map(|line| serde_json::from_str::<DedupJob>(line).ok())
        .collect::<Vec<_>>();

    let now = Utc::now();
    let mut deferred = Vec::new();
    let mut ready = Vec::new();
    for job in jobs {
        if job.next_attempt_at.is_some_and(|ts| ts > now) {
            deferred.push(job);
        } else {
            ready.push(job);
        }
    }
    ready.sort_by(|a, b| a.created_at.cmp(&b.created_at));

    let mut processed = 0u32;
    let mut remaining = Vec::new();
    let mut stats = load_dedup_worker_stats(config);

    let split_at = config.async_memory.batch_size.min(ready.len());
    let ready_tail = ready.split_off(split_at);
    let to_process = ready;

    for job in to_process {
        match process_dedup_job(config, job.clone()).await {
            Ok(done) => {
                processed += done;
                stats.processed += done as u64;
            }
            Err(e) => {
                tracing::warn!("dedup worker job failed: {e}");
                if job.attempts + 1 >= config.async_memory.max_retries {
                    let _ = append_dedup_dead_letter(config, &job, &e.to_string());
                    stats.dead_lettered += 1;
                } else {
                    remaining.push(reschedule_dedup_job(config, job));
                    stats.requeued += 1;
                }
            }
        }
    }

    remaining.extend(ready_tail);
    remaining.extend(deferred);

    if !remaining.is_empty() {
        use std::io::Write;
        let tmp_path = path.with_extension("jsonl.tmp");
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp_path)?;
        for job in &remaining {
            writeln!(file, "{}", serde_json::to_string(job)?)?;
        }
        file.sync_all()?;
        std::fs::rename(&tmp_path, path)?;
    }

    let _ = std::fs::remove_file(inflight);
    stats.last_run_at = Some(Utc::now().to_rfc3339());
    let _ = save_dedup_worker_stats(config, &stats);
    Ok(processed)
}

async fn process_dedup_job(config: &ReinConfig, job: DedupJob) -> anyhow::Result<u32> {
    let store = config.open_store()?;
    let relation = crate::ops::resolve_dedup_job_async(
        &store,
        config,
        &job.existing_id,
        &job.new_id,
        job.lexical_score,
        &job.reason,
    )
    .await?;
    tracing::info!(
        "dedup worker: job {} resolved {} vs {} => {}",
        job.id,
        job.existing_id,
        job.new_id,
        relation
    );
    Ok(1)
}

fn cleanup_job_fingerprint(job: &CleanupJob) -> String {
    let mut topics = job.topics.clone();
    topics.sort();
    topics.dedup();
    format!(
        "topic={:?}|topics={:?}|pattern={:?}|all={}|exact={}|dry={}",
        job.topic, topics, job.pattern, job.all, job.exact_topics, job.dry_run
    )
}

fn dedup_job_fingerprint(job: &DedupJob) -> String {
    let (left, right) = if job.existing_id <= job.new_id {
        (&job.existing_id, &job.new_id)
    } else {
        (&job.new_id, &job.existing_id)
    };
    format!("{left}|{right}|{}", job.reason)
}

fn read_cleanup_jobs(path: &std::path::Path) -> Vec<CleanupJob> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|line| serde_json::from_str::<CleanupJob>(line).ok())
        .collect()
}

fn read_dedup_jobs(path: &std::path::Path) -> Vec<DedupJob> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|line| serde_json::from_str::<DedupJob>(line).ok())
        .collect()
}

fn reschedule_cleanup_job(config: &ReinConfig, mut job: CleanupJob) -> CleanupJob {
    let attempts = job.attempts + 1;
    let exp = job.attempts.min(10);
    let backoff = config
        .async_memory
        .base_backoff_ms
        .saturating_mul(2u64.saturating_pow(exp));
    job.attempts = attempts;
    job.next_attempt_at = Some(Utc::now() + chrono::Duration::milliseconds(backoff as i64));
    job
}

fn reschedule_dedup_job(config: &ReinConfig, mut job: DedupJob) -> DedupJob {
    let attempts = job.attempts + 1;
    let exp = job.attempts.min(10);
    let backoff = config
        .async_memory
        .base_backoff_ms
        .saturating_mul(2u64.saturating_pow(exp));
    job.attempts = attempts;
    job.next_attempt_at = Some(Utc::now() + chrono::Duration::milliseconds(backoff as i64));
    job
}

fn append_raw_archive(
    config: &ReinConfig,
    mode: MemoryJobMode,
    source: &str,
    source_label: &str,
    agent_label: &str,
    is_subagent: bool,
    priority: u8,
    source_query: Option<&str>,
    text: &str,
) -> anyhow::Result<()> {
    let path = archive_path(config);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let payload = serde_json::json!({
        "id": ulid::Ulid::new().to_string(),
        "mode": mode,
        "source": source,
        "source_label": source_label,
        "agent_label": agent_label,
        "is_subagent": is_subagent,
        "priority": priority,
        "source_query": source_query,
        "text": text,
        "created_at": Utc::now().to_rfc3339(),
    });
    append_jsonl(&path, &serde_json::to_string(&payload)?)
}

#[allow(clippy::too_many_arguments)]
fn suppress_duplicate_event(
    config: &ReinConfig,
    source: &str,
    agent_label: &str,
    project: Option<&str>,
    provenance: Option<&[crate::store::provenance::Provenance]>,
    is_subagent: bool,
    is_full: bool,
    source_query: Option<&str>,
    text: &str,
) -> anyhow::Result<SuppressVerdict> {
    let path = recent_events_path(config);
    let now = Utc::now();
    let mut state = load_recent_events(config);
    let window_ms = config.async_memory.fingerprint_window_ms as i64;

    state
        .items
        .retain(|item| (now - item.created_at).num_milliseconds() <= window_ms);

    let normalized = normalized_event_text(source, source_query, text);
    let normalized_len = normalized.chars().count();
    const PREVIEW_CHARS: usize = 2000;
    let preview: String = normalized.chars().take(PREVIEW_CHARS).collect();
    let fingerprint = sha256_hex(&preview);
    let tail: String = normalized
        .chars()
        .rev()
        .take(PREVIEW_CHARS)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let tail_fingerprint = sha256_hex(&tail);
    // Cross-agent exact-duplicate fingerprint: hash the RAW (already
    // secret-redacted) event text verbatim — NOT the lossy
    // `normalized_event_text`, which lowercases and strips punctuation /
    // operators (so `if x == y` and `if x != y` would collide). Raw bytes give
    // a true content identity that is:
    //   - exact   → distinct code-bearing events never collide;
    //   - full    → no truncation-prefix collision;
    //   - source-agnostic → the same buffered content re-queued by different
    //     hooks (mid-session `hook_post` flush vs `hook_stop` /
    //     `hook_stop_incremental`) hashes identically and IS caught.
    // Byte-identical text from one contributor within the window can only be
    // a double-capture, never two independent observations.
    let full_fingerprint = sha256_hex(text);

    let mut saw_duplicate = false;
    let mut saw_extension = false;
    for item in state.items.iter() {
        // v0.37 hook-dup fix — Full-over-Quick, applied UNIFORMLY first: an
        // incoming Full job is never suppressed by a stored Quick entry on ANY
        // match path (mirrors the pending-queue exception). A Full extraction
        // is higher fidelity than the Quick one it may share content with, so
        // it must always be allowed through.
        if is_full && !item.is_full {
            continue;
        }
        // An earlier event makes this one a duplicate only when both would
        // be recorded for the same contributor. The same text seen by
        // another agent, or in another project, is extracted again so that
        // its contributor reaches the memory. Applies to every path below.
        if !same_attribution(
            &item.agent_label,
            item.project.as_deref(),
            item.provenance.as_deref(),
            agent_label,
            project,
            provenance,
        ) {
            continue;
        }
        // FULL-content exact match: catches the post-flush + stop re-queue of
        // identical buffered content even when the two firings carry
        // different hook sources or run ids of one agent. Hashing the full
        // text (not the truncated preview) means a shared preamble with a
        // differing tail cannot false-suppress a distinct event. Guarded on
        // non-empty so legacy cache rows (no `full_fingerprint`) never match.
        if !item.full_fingerprint.is_empty() && item.full_fingerprint == full_fingerprint {
            saw_duplicate = true;
            break;
        }
        // Same-run path: truncated-preview fingerprint + fuzzy similarity,
        // scoped to the exact agent label (run id included) so similar
        // content from another run is not suppressed here.
        if item.agent_label != agent_label {
            continue;
        }
        if is_subagent && !item.agent_label.contains(":") {
            continue;
        }
        // v1.2 audit F2 (High): a strict prefix EXTENSION is the same growing
        // document with NEW tail content (the per-turn Stop firing shape:
        // each firing re-renders the full transcript, so successive texts are
        // prefix-extending). Suppressing it as a duplicate permanently lost
        // every turn after the first capture in a continuously-active session
        // — each suppressed firing re-pushed a fresh-timestamp entry with the
        // SAME prefix fingerprint, so the window self-renewed forever.
        // Extension test: stored entry knows its full normalized length
        // (0 = legacy row → unknown → keep old suppress behavior), incoming
        // is strictly longer, and incoming's prefix at the stored PREVIEW
        // length is char-identical to the stored preview.
        let stored_preview_len = item.preview.chars().count();
        let is_extension = item.normalized_len > 0
            && normalized_len > item.normalized_len
            && stored_preview_len > 0
            && normalized
                .chars()
                .take(stored_preview_len)
                .eq(item.preview.chars());
        if item.fingerprint == fingerprint
            || crate::extract::similarity(&item.preview, &preview) > 0.94
        {
            if is_extension {
                saw_extension = true;
                continue;
            }
            // Both texts run past the preview and end differently: the
            // preview cannot tell them apart, the full fingerprints already
            // differ, so this is distinct content, not a re-capture.
            if !item.tail_fingerprint.is_empty()
                && item.normalized_len > PREVIEW_CHARS
                && normalized_len > PREVIEW_CHARS
                && item.tail_fingerprint != tail_fingerprint
            {
                continue;
            }
            saw_duplicate = true;
            break;
        }
    }
    let verdict = if saw_duplicate {
        SuppressVerdict::Duplicate
    } else if saw_extension {
        SuppressVerdict::Extension
    } else {
        SuppressVerdict::New
    };

    state.items.push(RecentEventEntry {
        fingerprint,
        full_fingerprint,
        is_full,
        tail_fingerprint,
        normalized_len,
        preview,
        agent_label: agent_label.to_string(),
        project: project.map(str::to_string),
        provenance: provenance.map(<[_]>::to_vec),
        created_at: now,
    });
    if state.items.len() > config.async_memory.recent_event_cache_size {
        let start = state.items.len() - config.async_memory.recent_event_cache_size;
        state.items = state.items.split_off(start);
    }
    save_recent_events(config, &path, &state)?;
    Ok(verdict)
}

fn load_recent_events(config: &ReinConfig) -> RecentEventState {
    let path = recent_events_path(config);
    let Ok(text) = std::fs::read_to_string(path) else {
        return RecentEventState::default();
    };
    serde_json::from_str(&text).unwrap_or_default()
}

fn save_recent_events(
    _config: &ReinConfig,
    path: &std::path::Path,
    state: &RecentEventState,
) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    // Atomic write: write to temp file then rename (prevents corruption on crash)
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(state)?)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn normalized_event_text(source: &str, source_query: Option<&str>, text: &str) -> String {
    let joined = match source_query {
        Some(query) => format!("{source}\n{query}\n{text}"),
        None => format!("{source}\n{text}"),
    };
    joined
        .to_lowercase()
        .chars()
        .map(|ch| {
            if ch.is_alphanumeric() || ('\u{4e00}'..='\u{9fff}').contains(&ch) || ch.is_whitespace()
            {
                ch
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn sha256_hex(s: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(s.as_bytes());
    format!("{:x}", hasher.finalize())
}

fn append_jsonl(path: &std::path::Path, line: &str) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let lock_path = std::path::PathBuf::from(format!("{}.lock", path.display()));
    with_advisory_lock(&lock_path, true, || {
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(path)?;
        writeln!(file, "{line}")?;
        Ok(())
    })
}

fn with_advisory_lock<T, F>(lock_path: &std::path::Path, blocking: bool, f: F) -> anyhow::Result<T>
where
    F: FnOnce() -> anyhow::Result<T>,
{
    if let Some(parent) = lock_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let lock_file = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(lock_path)?;
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let mode = if blocking {
            libc::LOCK_EX
        } else {
            libc::LOCK_EX | libc::LOCK_NB
        };
        let rc = unsafe { libc::flock(lock_file.as_raw_fd(), mode) };
        if rc != 0 {
            return Err(std::io::Error::last_os_error().into());
        }
    }
    let result = f();
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let _ = unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_UN) };
    }
    drop(lock_file);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn queue_test_config(dir: &tempfile::TempDir) -> ReinConfig {
        let mut config = ReinConfig::default();
        config.hooks.buffer_dir = dir.path().join("buffers").display().to_string();
        config.database.path = dir.path().join("memories.db").display().to_string();
        config
    }

    #[test]
    fn recover_idle_inflight_queues_moves_jobs_back_when_no_worker_runs() {
        let dir = tempfile::tempdir().unwrap();
        let config = queue_test_config(&dir);
        let inflight = inflight_path(&config);
        std::fs::create_dir_all(inflight.parent().unwrap()).unwrap();
        std::fs::write(&inflight, "{\"job\":1}\n{\"job\":2}\n").unwrap();
        let dedup_inflight = dedup_inflight_path(&config);
        std::fs::write(&dedup_inflight, "{\"job\":3}\n").unwrap();

        let recovered = recover_idle_inflight_queues(&config);
        assert_eq!(recovered, vec![("memory", 2), ("dedup", 1)]);
        assert!(!inflight.exists());
        assert!(!dedup_inflight.exists());
        let queue_text = std::fs::read_to_string(queue_path(&config)).unwrap();
        assert!(queue_text.contains("{\"job\":1}"));
        assert!(queue_text.contains("{\"job\":2}"));
        assert_eq!(
            std::fs::read_to_string(dedup_queue_path(&config)).unwrap(),
            "{\"job\":3}\n"
        );
        assert!(recover_idle_inflight_queues(&config).is_empty());
    }

    /// Audit U19-01: while a worker holds its drain lock the inflight file
    /// is that worker's claimed batch; doctor must leave both files alone or
    /// every job in the batch runs twice.
    #[cfg(unix)]
    #[test]
    fn recover_idle_inflight_queues_skips_a_queue_whose_worker_is_running() {
        let dir = tempfile::tempdir().unwrap();
        let config = queue_test_config(&dir);
        let inflight = inflight_path(&config);
        std::fs::create_dir_all(inflight.parent().unwrap()).unwrap();
        std::fs::write(&inflight, "{\"job\":1}\n").unwrap();
        let queue = queue_path(&config);
        std::fs::write(&queue, "{\"job\":2}\n").unwrap();

        let worker_lock = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(drain_lock_path(&config))
            .unwrap();
        let fd = std::os::fd::AsRawFd::as_raw_fd(&worker_lock);
        assert_eq!(unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) }, 0);

        assert!(recover_idle_inflight_queues(&config).is_empty());
        assert_eq!(
            std::fs::read_to_string(&inflight).unwrap(),
            "{\"job\":1}\n",
            "the running worker's batch is untouched"
        );
        assert_eq!(std::fs::read_to_string(&queue).unwrap(), "{\"job\":2}\n");

        let _ = unsafe { libc::flock(fd, libc::LOCK_UN) };
        drop(worker_lock);
        assert_eq!(recover_idle_inflight_queues(&config), vec![("memory", 1)]);
    }

    #[test]
    fn normalize_event_text_collapses_punctuation() {
        let a = normalized_event_text("hook_stop", Some("hello"), "Fixed sqlite-locking!");
        let b = normalized_event_text("hook_stop", Some("hello"), "Fixed sqlite locking.");
        assert!(crate::extract::similarity(&a, &b) > 0.94);
    }

    #[test]
    fn raw_full_fingerprint_distinguishes_shared_preview_different_tail() {
        // v0.37 hook-dup safety: two events sharing the first 2000 normalized
        // chars but differing in the tail collide on the truncated preview
        // fingerprint yet must produce DIFFERENT RAW full fingerprints — so the
        // exact-dup check (which keys off the raw full fingerprint)
        // can never false-suppress a distinct long event with a shared preamble.
        let shared = "x ".repeat(1500); // ~3000 chars >> the 2000-char preview cap
        let a = format!("{shared} alpha tail");
        let b = format!("{shared} beta tail");
        let a_preview: String = normalized_event_text("hook_post", None, &a)
            .chars()
            .take(2000)
            .collect();
        let b_preview: String = normalized_event_text("hook_post", None, &b)
            .chars()
            .take(2000)
            .collect();
        assert_eq!(
            sha256_hex(&a_preview),
            sha256_hex(&b_preview),
            "previews must collide on the shared 2000-char prefix"
        );
        assert_ne!(
            sha256_hex(&a),
            sha256_hex(&b),
            "raw full fingerprints must differ on the distinct tails"
        );
    }

    #[test]
    fn raw_full_fingerprint_preserves_code_operators() {
        // The raw (unnormalized) hash must distinguish code-bearing events that
        // differ only in operators — `normalized_event_text` strips `==`/`!=`
        // to the same text, so the exact-duplicate path MUST hash raw bytes.
        let a = "if x == y { merge() }";
        let b = "if x != y { merge() }";
        assert_eq!(
            normalized_event_text("", None, a),
            normalized_event_text("", None, b),
            "normalization collapses the operators (why raw hashing is required)"
        );
        assert_ne!(
            sha256_hex(a),
            sha256_hex(b),
            "raw full fingerprints must NOT collide on distinct operators"
        );
    }

    fn isolated_config() -> (ReinConfig, tempfile::TempDir) {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let mut config = ReinConfig::default();
        config.database.path = tmp
            .path()
            .join("queue-test.db")
            .to_string_lossy()
            .into_owned();
        config.hooks.buffer_dir = tmp.path().join("buffer").to_string_lossy().into_owned();
        (config, tmp)
    }

    /// v1.2 audit F2 (High): the per-turn Stop firing shape — successive
    /// prefix-extending transcripts — must classify as Extension (new tail
    /// content), while a re-send of identical content stays Duplicate.
    /// Pre-fix, the extension was suppressed AND re-pushed a fresh-timestamp
    /// entry with the same prefix fingerprint, so a continuously-active
    /// session never ingested anything past the first capture.
    #[test]
    fn suppressor_keeps_distinct_tails_behind_a_shared_preview() {
        let (config, _tmp) = isolated_config();
        let preamble = "Diagnostics: service X returned 503 on every probe tonight.\n".repeat(60); // >> 2000-char preview
        let a = "the certificate expired";
        let b = "the balancer drained   "; // padded to the same length
        assert_eq!(a.len(), b.len());
        let first = format!("{preamble}Root cause: {a}.\n");
        let second = format!("{preamble}Root cause: {b}.\n");
        assert_eq!(
            first.len(),
            second.len(),
            "equal length defeats the extension rule"
        );
        let v1 = suppress_duplicate_event(
            &config,
            "hook_stop",
            "main",
            None,
            None,
            false,
            true,
            None,
            &first,
        )
        .unwrap();
        assert_eq!(v1, SuppressVerdict::New);
        let v2 = suppress_duplicate_event(
            &config,
            "hook_stop",
            "main",
            None,
            None,
            false,
            true,
            None,
            &second,
        )
        .unwrap();
        assert_eq!(
            v2,
            SuppressVerdict::New,
            "a different conclusion is a different event"
        );
        // An exact re-send is still a duplicate.
        let v3 = suppress_duplicate_event(
            &config,
            "hook_stop",
            "main",
            None,
            None,
            false,
            true,
            None,
            &second,
        )
        .unwrap();
        assert_eq!(v3, SuppressVerdict::Duplicate);
    }

    #[test]
    fn suppressor_classifies_prefix_extension_vs_duplicate() {
        let (config, _tmp) = isolated_config();
        let base =
            "User: we decided to use postgres for billing because sqlite locks.\n".repeat(40); // well past the 2000-char preview cap
        let extended = format!("{base}Assistant: noted, migration plan saved.\n");
        let extended_more = format!("{extended}User: also pin MSRV at 1.86.\n");

        let v1 = suppress_duplicate_event(
            &config,
            "hook_stop",
            "main",
            None,
            None,
            false,
            true,
            None,
            &base,
        )
        .unwrap();
        assert_eq!(v1, SuppressVerdict::New);

        let v2 = suppress_duplicate_event(
            &config,
            "hook_stop",
            "main",
            None,
            None,
            false,
            true,
            None,
            &base,
        )
        .unwrap();
        assert_eq!(
            v2,
            SuppressVerdict::Duplicate,
            "identical re-send stays duplicate"
        );

        let v3 = suppress_duplicate_event(
            &config,
            "hook_stop",
            "main",
            None,
            None,
            false,
            true,
            None,
            &extended,
        )
        .unwrap();
        assert_eq!(
            v3,
            SuppressVerdict::Extension,
            "longer prefix-extension must pass"
        );

        let v4 = suppress_duplicate_event(
            &config,
            "hook_stop",
            "main",
            None,
            None,
            false,
            true,
            None,
            &extended_more,
        )
        .unwrap();
        assert_eq!(
            v4,
            SuppressVerdict::Extension,
            "every further growth step is again an extension"
        );

        let v5 = suppress_duplicate_event(
            &config,
            "hook_stop",
            "main",
            None,
            None,
            false,
            true,
            None,
            &extended_more,
        )
        .unwrap();
        assert_eq!(
            v5,
            SuppressVerdict::Duplicate,
            "re-send of the latest snapshot is a duplicate again"
        );
    }

    /// v1.2 audit F2: pending-queue replacement — an extension swaps the
    /// still-pending shorter snapshot in place (same id, reset attempts,
    /// latest text/session payload), leaving unrelated jobs untouched.
    #[test]
    fn pending_extension_replaces_matching_job_in_place() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let path = tmp.path().join("memory_queue");
        let job = |id: &str, agent: &str, text: &str| MemoryJob {
            id: id.into(),
            mode: MemoryJobMode::Full,
            source: "ingest_session".into(),
            source_label: "source:main-agent".into(),
            agent_label: agent.into(),
            is_subagent: false,
            priority: 95,
            source_query: None,
            text: text.into(),
            artifact_id: Some("artifact-old".into()),
            session_json: Some("{\"old\":true}".into()),
            attempts: 2,
            next_attempt_at: None,
            created_at: Utc::now().to_rfc3339(),
            project: None,
            provenance: None,
        };
        let lines = [
            serde_json::to_string(&job("other", "subagent:x", "unrelated text")).unwrap(),
            serde_json::to_string(&job("target", "main", "session transcript v1")).unwrap(),
        ];
        std::fs::write(&path, lines.join("\n") + "\n").unwrap();

        let outcome = try_replace_pending_extension(
            &path,
            "main",
            "ingest_session",
            "session transcript v1 plus a new turn",
            &MemoryJobMode::Full,
            &Some("artifact-new".into()),
            &Some("{\"new\":true}".into()),
            None,
            None,
        )
        .unwrap();
        assert_eq!(outcome, Some(EnqueueOutcome::Replaced));

        let content = std::fs::read_to_string(&path).unwrap();
        let jobs: Vec<MemoryJob> = content
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(jobs.len(), 2, "no jobs added or lost");
        assert_eq!(jobs[0].text, "unrelated text", "unrelated job untouched");
        let replaced = &jobs[1];
        assert_eq!(replaced.id, "target", "queue position + id preserved");
        assert_eq!(replaced.text, "session transcript v1 plus a new turn");
        assert_eq!(replaced.artifact_id.as_deref(), Some("artifact-new"));
        assert_eq!(replaced.session_json.as_deref(), Some("{\"new\":true}"));
        assert_eq!(replaced.attempts, 0, "retry counters reset for new content");

        // Non-extension (different document) must not match anything.
        let none = try_replace_pending_extension(
            &path,
            "main",
            "ingest_session",
            "a completely different document",
            &MemoryJobMode::Full,
            &None,
            &None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(none, None);
    }

    const TEST_PROJECT: &str = "github.com/acme/widgets";

    fn project_job(mode: MemoryJobMode, project: Option<&str>) -> MemoryJob {
        MemoryJob {
            id: "j1".into(),
            mode,
            source: "hook_post".into(),
            source_label: "source:main-agent".into(),
            agent_label: "codex".into(),
            is_subagent: false,
            priority: 10,
            source_query: None,
            text: "t".into(),
            artifact_id: None,
            session_json: None,
            attempts: 0,
            next_attempt_at: None,
            created_at: "2026-12-09T00:00:00Z".into(),
            project: project.map(str::to_string),
            provenance: None,
        }
    }

    fn docker_item() -> crate::extract::llm::ExtractedMemory {
        crate::extract::llm::ExtractedMemory {
            topic: "docker".into(),
            summary: "compose setup".into(),
            content: "Use docker compose for local development and testing".into(),
            keywords: vec![],
            importance: "high".into(),
            should_store: true,
            quality_confidence: 0.9,
        }
    }

    /// The one stored memory carries the job's agent and project as a
    /// provenance row, the `agent:` search keyword, and no `project:` keyword.
    fn assert_single_memory_has_project(config: &ReinConfig, project: Option<&str>) {
        use crate::types::traits::MemoryStore;
        let store = config.open_store().unwrap();
        let ids: Vec<String> = {
            let mut stmt = store.conn().prepare("SELECT id FROM memories").unwrap();
            let rows = stmt.query_map([], |r| r.get(0)).unwrap();
            rows.map(|r| r.unwrap()).collect()
        };
        assert_eq!(ids.len(), 1);
        let keywords = store.get(&ids[0]).unwrap().keywords;
        assert!(keywords.iter().any(|k| k == "agent:codex"));
        assert!(!keywords.iter().any(|k| k.starts_with("project:")));
        let rows = store.provenance_for(&ids[0]).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].agent, "codex");
        assert_eq!(rows[0].project, project.unwrap_or(""));
        assert_eq!(rows[0].origin, "hook");
    }

    #[test]
    fn memory_job_without_a_project_field_still_deserializes() {
        let job = project_job(MemoryJobMode::Quick, Some(TEST_PROJECT));
        let mut value = serde_json::to_value(&job).unwrap();
        assert_eq!(value["project"], TEST_PROJECT);
        value.as_object_mut().unwrap().remove("project");
        let old: MemoryJob = serde_json::from_value(value).unwrap();
        assert_eq!(old.project, None);
    }

    #[test]
    fn queued_job_keeps_its_project_on_disk() {
        let (config, _tmp) = isolated_config();
        let outcome = queue_memory_job(
            &config,
            MemoryJobMode::Quick,
            "hook_post",
            "source:main-agent",
            "codex".to_string(),
            false,
            10,
            None,
            "The staging deploy job needs the VPN to be up first.".to_string(),
            Some(TEST_PROJECT.to_string()),
        )
        .unwrap();
        assert_eq!(outcome, EnqueueOutcome::Enqueued);
        let outcome = queue_memory_job_with_session(
            &config,
            MemoryJobMode::Full,
            "ingest_session",
            "source:main-agent",
            "codex".to_string(),
            false,
            95,
            None,
            "An unrelated transcript about rotating the database credentials.".to_string(),
            Some("artifact".to_string()),
            None,
            None,
        )
        .unwrap();
        assert_eq!(outcome, EnqueueOutcome::Enqueued);

        let content = std::fs::read_to_string(queue_path(&config)).unwrap();
        let jobs: Vec<MemoryJob> = content
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(jobs.len(), 2);
        assert_eq!(jobs[0].project.as_deref(), Some(TEST_PROJECT));
        assert_eq!(jobs[1].project, None);
    }

    fn session_with_turn(content: &str) -> crate::types::SessionIngest {
        crate::types::SessionIngest {
            schema_version: 1,
            artifact_kind: "session".to_string(),
            session_id: Some("s-1".to_string()),
            title: None,
            started_at: None,
            ended_at: None,
            summary: None,
            source_agent: None,
            source_label: None,
            compact_summary: None,
            tool_outputs: vec![],
            turns: vec![crate::types::SessionTurn {
                role: "assistant".to_string(),
                content: content.to_string(),
            }],
        }
    }

    fn pending_jobs(config: &ReinConfig) -> Vec<MemoryJob> {
        std::fs::read_to_string(queue_path(config))
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    #[test]
    fn session_job_keeps_its_project_on_disk() {
        let (config, _tmp) = isolated_config();
        let session = session_with_turn("The staging deploy job needs the VPN to be up first.");
        let report = crate::ops::enqueue_ingest_session(
            &config,
            &session,
            Some("codex"),
            false,
            crate::ops::IngestSource::Hook {
                project: Some(TEST_PROJECT.to_string()),
            },
        )
        .unwrap();
        assert!(report.queued);
        let jobs = pending_jobs(&config);
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].project.as_deref(), Some(TEST_PROJECT));
        assert!(matches!(jobs[0].mode, MemoryJobMode::Full));
        assert_eq!(jobs[0].agent_label, "codex");
        assert_eq!(jobs[0].artifact_id, report.artifact_id);
    }

    #[test]
    fn session_job_without_a_project_has_none() {
        let (config, _tmp) = isolated_config();
        let session = session_with_turn("Rotating the database credentials takes two steps.");
        let report = crate::ops::enqueue_ingest_session(
            &config,
            &session,
            Some("codex"),
            false,
            crate::ops::IngestSource::Hook { project: None },
        )
        .unwrap();
        assert!(report.queued);
        let jobs = pending_jobs(&config);
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].project, None);
    }

    #[test]
    fn an_empty_session_queues_nothing() {
        let (config, _tmp) = isolated_config();
        let mut session = session_with_turn("unused");
        session.session_id = None;
        session.turns.clear();
        let report = crate::ops::enqueue_ingest_session(
            &config,
            &session,
            Some("codex"),
            false,
            crate::ops::IngestSource::Hook {
                project: Some(TEST_PROJECT.to_string()),
            },
        )
        .unwrap();
        assert!(!report.queued);
        assert!(pending_jobs(&config).is_empty());
    }

    const OTHER_PROJECT: &str = "github.com/acme/gadgets";
    const PENDING_TEXT: &str = "The staging deploy job needs the VPN to be up before the runner \
         starts, and the runner must hold the deploy lock for the whole rollout window.";
    const SIMILAR_TEXT: &str = "The staging deploy job needs the VPN to be up before the runner \
         starts, and the runner must hold the deploy lock for the whole rollout window today.";

    /// Put one pending job from `agent` / `project` straight into the queue
    /// file, then send a near-identical event from `incoming_agent` /
    /// `incoming_project` through the real enqueue path. Seeding the file
    /// keeps the recent-events suppressor out of the picture, so the outcome
    /// is decided by the pending-queue check alone.
    fn enqueue_similar_to_pending(
        pending: (&str, Option<&str>),
        incoming: (&str, Option<&str>),
    ) -> (EnqueueOutcome, Vec<MemoryJob>) {
        assert!(crate::extract::similarity(PENDING_TEXT, SIMILAR_TEXT) > 0.85);
        let (config, _tmp) = isolated_config();
        let mut job = project_job(MemoryJobMode::Quick, pending.1);
        job.agent_label = pending.0.to_string();
        job.text = PENDING_TEXT.to_string();
        let path = queue_path(&config);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, serde_json::to_string(&job).unwrap() + "\n").unwrap();
        let outcome = queue_memory_job(
            &config,
            MemoryJobMode::Quick,
            "hook_post",
            "source:main-agent",
            incoming.0.to_string(),
            false,
            10,
            None,
            SIMILAR_TEXT.to_string(),
            incoming.1.map(str::to_string),
        )
        .unwrap();
        (outcome, pending_jobs(&config))
    }

    #[test]
    fn similar_events_from_different_projects_are_both_queued() {
        for (pending, incoming) in [
            (Some(TEST_PROJECT), Some(OTHER_PROJECT)),
            (Some(TEST_PROJECT), None),
            (None, Some(OTHER_PROJECT)),
        ] {
            let (outcome, jobs) =
                enqueue_similar_to_pending(("codex", pending), ("codex", incoming));
            assert_eq!(outcome, EnqueueOutcome::Enqueued);
            assert_eq!(jobs.len(), 2);
            assert_eq!(jobs[0].project.as_deref(), pending);
            assert_eq!(jobs[0].text, PENDING_TEXT);
            assert_eq!(jobs[1].project.as_deref(), incoming);
            assert_eq!(jobs[1].text, SIMILAR_TEXT);
        }
    }

    #[test]
    fn similar_events_from_different_agents_are_both_queued() {
        let (outcome, jobs) = enqueue_similar_to_pending(
            ("codex", Some(TEST_PROJECT)),
            ("claude-code", Some(TEST_PROJECT)),
        );
        assert_eq!(outcome, EnqueueOutcome::Enqueued);
        assert_eq!(jobs.len(), 2);
        assert_eq!(jobs[0].agent_label, "codex");
        assert_eq!(jobs[1].agent_label, "claude-code");
        assert_eq!(jobs[1].project.as_deref(), Some(TEST_PROJECT));
    }

    #[test]
    fn similar_events_from_the_same_agent_and_project_are_still_collapsed() {
        for project in [Some(TEST_PROJECT), None] {
            let (outcome, jobs) =
                enqueue_similar_to_pending(("codex", project), ("codex", project));
            assert_eq!(outcome, EnqueueOutcome::CoveredByPending);
            assert_eq!(jobs.len(), 1);
            assert_eq!(jobs[0].text, PENDING_TEXT);
        }
    }

    #[test]
    fn extension_does_not_replace_a_job_from_another_project() {
        let (config, _tmp) = isolated_config();
        let base =
            "User: we decided to use postgres for billing because sqlite locks.\n".repeat(40);
        let extended = format!("{base}Assistant: noted, migration plan saved.\n");
        let enqueue = |text: &str, project: &str| {
            queue_memory_job(
                &config,
                MemoryJobMode::Full,
                "hook_stop",
                "source:main-agent",
                "codex".to_string(),
                false,
                95,
                None,
                text.to_string(),
                Some(project.to_string()),
            )
            .unwrap()
        };
        assert_eq!(enqueue(&base, TEST_PROJECT), EnqueueOutcome::Enqueued);
        // Same agent and source, a strict extension of the pending text, but
        // fired in another project: it is its own job.
        assert_eq!(enqueue(&extended, OTHER_PROJECT), EnqueueOutcome::Enqueued);

        let jobs = pending_jobs(&config);
        assert_eq!(jobs.len(), 2);
        assert_eq!(jobs[0].project.as_deref(), Some(TEST_PROJECT));
        assert_eq!(jobs[0].text, base);
        assert_eq!(jobs[1].project.as_deref(), Some(OTHER_PROJECT));
        assert_eq!(jobs[1].text, extended);

        // The same extension from the pending job's own project still
        // replaces that job in place.
        let extended_more = format!("{base}Assistant: noted.\nUser: also pin the MSRV.\n");
        assert_eq!(
            enqueue(&extended_more, TEST_PROJECT),
            EnqueueOutcome::Replaced
        );
        let jobs = pending_jobs(&config);
        assert_eq!(jobs.len(), 2);
        assert_eq!(jobs[0].project.as_deref(), Some(TEST_PROJECT));
        assert_eq!(jobs[0].text, extended_more);
        assert_eq!(jobs[1].text, extended);
    }

    #[test]
    fn pending_extension_replaces_only_a_job_with_the_same_project() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let path = tmp.path().join("memory_queue");
        // Returns the outcome and the project the pending job ends up with.
        let replace = |pending: Option<&str>, incoming: Option<&str>| {
            let mut job = project_job(MemoryJobMode::Full, pending);
            job.text = "session transcript v1".into();
            std::fs::write(&path, serde_json::to_string(&job).unwrap() + "\n").unwrap();
            let outcome = try_replace_pending_extension(
                &path,
                "codex",
                "hook_post",
                "session transcript v1 plus a new turn",
                &MemoryJobMode::Full,
                &None,
                &None,
                incoming,
                None,
            )
            .unwrap();
            let content = std::fs::read_to_string(&path).unwrap();
            assert_eq!(content.lines().count(), 1);
            let job: MemoryJob = serde_json::from_str(content.lines().next().unwrap()).unwrap();
            assert_eq!(
                job.text == "session transcript v1 plus a new turn",
                outcome.is_some()
            );
            (outcome, job.project)
        };
        let replaced = Some(EnqueueOutcome::Replaced);
        let project = Some(TEST_PROJECT.to_string());
        assert_eq!(
            replace(Some(TEST_PROJECT), Some(TEST_PROJECT)),
            (replaced, project.clone())
        );
        assert_eq!(replace(None, None), (replaced, None));
        // Unknown equals only unknown; a different project never matches.
        assert_eq!(replace(None, Some(TEST_PROJECT)), (None, None));
        assert_eq!(replace(Some(TEST_PROJECT), None), (None, project.clone()));
        assert_eq!(
            replace(Some(TEST_PROJECT), Some(OTHER_PROJECT)),
            (None, project)
        );
    }

    #[test]
    fn quick_job_persists_with_the_job_project() {
        let (config, _tmp) = isolated_config();
        let job = project_job(MemoryJobMode::Quick, Some(TEST_PROJECT));
        let stored = persist_quick_job(&config, &job, vec![docker_item()]).unwrap();
        assert_eq!(stored, 1);
        assert_single_memory_has_project(&config, Some(TEST_PROJECT));
    }

    #[test]
    fn quick_job_without_a_project_persists_no_project_keyword() {
        let (config, _tmp) = isolated_config();
        let job = project_job(MemoryJobMode::Quick, None);
        let stored = persist_quick_job(&config, &job, vec![docker_item()]).unwrap();
        assert_eq!(stored, 1);
        assert_single_memory_has_project(&config, None);
    }

    #[test]
    fn full_job_persists_with_the_job_project() {
        let (config, _tmp) = isolated_config();
        let job = project_job(MemoryJobMode::Full, Some(TEST_PROJECT));
        assert!(job_session(&job).is_none());
        let result = crate::extract::llm::ExtractionResult {
            memories: vec![docker_item()],
            ..Default::default()
        };
        let stored = persist_full_job(&config, &job, result).unwrap();
        assert_eq!(stored, 1);
        assert_single_memory_has_project(&config, Some(TEST_PROJECT));
    }

    #[test]
    fn session_job_persists_with_the_job_project() {
        let (config, _tmp) = isolated_config();
        let mut job = project_job(MemoryJobMode::Full, Some(TEST_PROJECT));
        job.session_json = Some(
            serde_json::json!({
                "turns": [{ "role": "user", "content": "How do we run it locally?" }]
            })
            .to_string(),
        );
        let session = job_session(&job).expect("session parses");
        let result = crate::extract::llm::ExtractionResult {
            memories: vec![docker_item()],
            ..Default::default()
        };
        let stored = persist_session_job(&config, &job, &session, result).unwrap();
        assert_eq!(stored, 1);
        assert_single_memory_has_project(&config, Some(TEST_PROJECT));
    }

    /// Every `(agent, project, origin)` in the table, sorted.
    fn all_contributors(config: &ReinConfig) -> Vec<(String, String, String)> {
        let store = config.open_store().unwrap();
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

    fn docker_result() -> crate::extract::llm::ExtractionResult {
        crate::extract::llm::ExtractionResult {
            memories: vec![docker_item()],
            ..Default::default()
        }
    }

    /// Queue a session the way the ingest op does for `caller` (without
    /// starting a worker), then run the worker's persist step on the job.
    fn ingest_through_the_queue(
        config: &ReinConfig,
        caller: crate::store::provenance::Provenance,
        agent_label: Option<&str>,
        session: &crate::types::SessionIngest,
    ) -> MemoryJob {
        let report = crate::ops::enqueue_ingest_session(
            config,
            session,
            agent_label,
            false,
            crate::ops::IngestSource::Caller(caller),
        )
        .unwrap();
        assert!(report.queued);
        let mut jobs = pending_jobs(config);
        assert_eq!(jobs.len(), 1);
        let job = jobs.remove(0);
        let session = job_session(&job).expect("session parses");
        let stored = persist_session_job(config, &job, &session, docker_result()).unwrap();
        assert_eq!(stored, 1);
        job
    }

    #[test]
    fn queued_ingest_records_the_client_and_marks_the_label_as_claimed() {
        use crate::store::provenance::{Provenance, ProvenanceOrigin};
        let (config, _tmp) = isolated_config();
        let runtime = crate::ops::OpsRuntime::for_mcp(std::sync::Arc::new(config.clone()))
            .with_client_label(Some("claude-desktop".to_string()))
            .with_project_from_cwd(false);
        let session = session_with_turn("How do we run the stack locally?");
        let job = ingest_through_the_queue(
            &config,
            runtime.caller_provenance(),
            Some("codex"),
            &session,
        );

        // The label parameter is still the job's keyword label.
        assert_eq!(job.agent_label, "codex");
        assert_eq!(job.project, None);
        assert_eq!(
            job.provenance,
            Some(vec![
                Provenance {
                    agent: Some("claude-desktop".to_string()),
                    project: None,
                    origin: ProvenanceOrigin::Client,
                },
                Provenance {
                    agent: Some("codex".to_string()),
                    project: None,
                    origin: ProvenanceOrigin::Claimed,
                },
            ])
        );
        assert_eq!(
            all_contributors(&config),
            vec![
                triple("claude-desktop", "", "client"),
                triple("codex", "", "claimed")
            ]
        );
        use crate::types::traits::MemoryStore;
        let store = config.open_store().unwrap();
        let id: String = store
            .conn()
            .query_row("SELECT id FROM memories", [], |r| r.get(0))
            .unwrap();
        assert!(store
            .get(&id)
            .unwrap()
            .keywords
            .iter()
            .any(|k| k == "agent:codex"));
    }

    #[test]
    fn queued_ingest_with_no_label_and_no_known_caller_records_nobody() {
        let (config, _tmp) = isolated_config();
        let runtime = crate::ops::OpsRuntime::for_rest(std::sync::Arc::new(config.clone()));
        let session = session_with_turn("How do we run the stack locally?");
        let job = ingest_through_the_queue(&config, runtime.caller_provenance(), None, &session);
        assert_eq!(job.agent_label, MANUAL_INGEST_LABEL);
        assert_eq!(job.provenance, Some(vec![]));
        assert_eq!(all_contributors(&config), Vec::new());
    }

    #[test]
    fn a_label_carried_inside_the_session_is_claimed_too() {
        let (config, _tmp) = isolated_config();
        let mut session = session_with_turn("How do we run the stack locally?");
        session.source_agent = Some("Grok-Build@run3".to_string());
        ingest_through_the_queue(
            &config,
            crate::store::provenance::Provenance::default(),
            Some("codex"),
            &session,
        );
        assert_eq!(
            all_contributors(&config),
            vec![
                triple("codex", "", "claimed"),
                triple("grok-build", "", "claimed")
            ]
        );
    }

    #[test]
    fn hook_queued_session_job_keeps_the_hook_origin() {
        let (config, _tmp) = isolated_config();
        let session = session_with_turn("How do we run the stack locally?");
        crate::ops::enqueue_ingest_session(
            &config,
            &session,
            Some("codex"),
            false,
            crate::ops::IngestSource::Hook {
                project: Some(TEST_PROJECT.to_string()),
            },
        )
        .unwrap();
        let job = pending_jobs(&config).remove(0);
        assert_eq!(job.provenance, None);
        // On disk a hook job carries no contributor list (the field is null).
        let raw = std::fs::read_to_string(queue_path(&config)).unwrap();
        let value: serde_json::Value = serde_json::from_str(raw.lines().next().unwrap()).unwrap();
        assert!(value["provenance"].is_null());
        let session = job_session(&job).unwrap();
        persist_session_job(&config, &job, &session, docker_result()).unwrap();
        assert_eq!(
            all_contributors(&config),
            vec![triple("codex", TEST_PROJECT, "hook")]
        );
    }

    #[test]
    fn memory_job_from_before_the_provenance_field_deserializes_as_a_hook_job() {
        // A queue line as rein 1.5.x and earlier builds of this branch wrote it.
        let old = r#"{"id":"j0","mode":"Quick","source":"hook_post",
            "source_label":"source:main-agent","agent_label":"codex","is_subagent":false,
            "priority":10,"source_query":null,"text":"t","created_at":"2026-12-09T00:00:00Z",
            "project":"github.com/acme/widgets"}"#;
        let job: MemoryJob = serde_json::from_str(old).unwrap();
        assert_eq!(job.provenance, None);
        assert_eq!(
            job_contributors(&job),
            vec![super::super::persist::hook_provenance(
                "codex",
                Some(TEST_PROJECT)
            )]
        );

        let (config, _tmp) = isolated_config();
        persist_quick_job(&config, &job, vec![docker_item()]).unwrap();
        assert_eq!(
            all_contributors(&config),
            vec![triple("codex", TEST_PROJECT, "hook")]
        );
    }

    #[test]
    fn an_old_ingest_job_never_records_the_fallback_label() {
        let (config, _tmp) = isolated_config();
        let mut job = project_job(MemoryJobMode::Full, None);
        job.agent_label = MANUAL_INGEST_LABEL.to_string();
        assert!(job_contributors(&job).iter().all(|who| who.is_empty()));
        persist_full_job(&config, &job, docker_result()).unwrap();
        assert_eq!(all_contributors(&config), Vec::new());
    }

    /// The proxy relays traffic of clients the server process knows nothing
    /// about: its own runtime label stays the search keyword, as before, but
    /// is not recorded as a contributor.
    #[test]
    fn proxied_response_is_queued_and_stored_without_a_contributor() {
        let (config, _tmp) = isolated_config();
        let text = "The staging deploy job needs the VPN to be up before the runner starts, \
             and the runner must hold the deploy lock for the whole rollout window.";
        let outcome =
            crate::proxy::extract::queue_proxy_response(&config, None, text.to_string()).unwrap();
        assert_eq!(outcome, EnqueueOutcome::Enqueued);

        let job = pending_jobs(&config).remove(0);
        assert_eq!(job.source, "proxy_response");
        assert_eq!(job.project, None);
        assert_eq!(
            job.provenance,
            Some(vec![]),
            "a proxied job names no contributor"
        );
        assert!(job_contributors(&job).is_empty());

        let stored = persist_quick_job(&config, &job, vec![docker_item()]).unwrap();
        assert_eq!(stored, 1);
        assert_eq!(all_contributors(&config), Vec::new());
        // The keyword is whatever label the job carries, unchanged.
        use crate::types::traits::MemoryStore;
        let store = config.open_store().unwrap();
        let id: String = store
            .conn()
            .query_row("SELECT id FROM memories", [], |r| r.get(0))
            .unwrap();
        let keyword = format!("agent:{}", job.agent_label);
        assert!(store.get(&id).unwrap().keywords.contains(&keyword));
    }

    /// One real hook-style enqueue (recent-events suppressor, pending
    /// checks and all).
    fn enqueue_event(
        config: &ReinConfig,
        agent: &str,
        project: Option<&str>,
        text: &str,
    ) -> EnqueueOutcome {
        queue_memory_job(
            config,
            MemoryJobMode::Quick,
            "hook_post",
            "source:main-agent",
            agent.to_string(),
            agent.contains(':'),
            10,
            None,
            text.to_string(),
            project.map(str::to_string),
        )
        .unwrap()
    }

    /// `(agent_label, project)` of every pending job, in queue order.
    fn pending_attribution(config: &ReinConfig) -> Vec<(String, Option<String>)> {
        pending_jobs(config)
            .into_iter()
            .map(|job| (job.agent_label, job.project))
            .collect()
    }

    #[test]
    fn identical_event_from_another_project_is_queued_again() {
        let (config, _tmp) = isolated_config();
        for (first, second) in [
            (Some(TEST_PROJECT), Some(OTHER_PROJECT)),
            (Some(TEST_PROJECT), None),
            (None, Some(OTHER_PROJECT)),
        ] {
            let _ = std::fs::remove_file(queue_path(&config));
            let _ = std::fs::remove_file(recent_events_path(&config));
            assert_eq!(
                enqueue_event(&config, "codex", first, PENDING_TEXT),
                EnqueueOutcome::Enqueued
            );
            // Byte-identical text: the full-fingerprint path.
            assert_eq!(
                enqueue_event(&config, "codex", second, PENDING_TEXT),
                EnqueueOutcome::Enqueued
            );
            assert_eq!(
                pending_attribution(&config),
                vec![
                    ("codex".to_string(), first.map(str::to_string)),
                    ("codex".to_string(), second.map(str::to_string)),
                ]
            );
        }
    }

    #[test]
    fn identical_event_from_another_agent_is_queued_again() {
        let (config, _tmp) = isolated_config();
        assert_eq!(
            enqueue_event(&config, "codex", Some(TEST_PROJECT), PENDING_TEXT),
            EnqueueOutcome::Enqueued
        );
        assert_eq!(
            enqueue_event(&config, "claude-code", Some(TEST_PROJECT), PENDING_TEXT),
            EnqueueOutcome::Enqueued
        );
        assert_eq!(
            pending_attribution(&config),
            vec![
                ("codex".to_string(), Some(TEST_PROJECT.to_string())),
                ("claude-code".to_string(), Some(TEST_PROJECT.to_string())),
            ]
        );
    }

    #[test]
    fn identical_event_from_the_same_agent_and_project_is_still_suppressed() {
        for project in [Some(TEST_PROJECT), None] {
            let (config, _tmp) = isolated_config();
            assert_eq!(
                enqueue_event(&config, "codex", project, PENDING_TEXT),
                EnqueueOutcome::Enqueued
            );
            assert_eq!(
                enqueue_event(&config, "codex", project, PENDING_TEXT),
                EnqueueOutcome::SuppressedDuplicate
            );
            assert_eq!(pending_jobs(&config).len(), 1);
        }
        // Two runs of one subagent type are the same contributor.
        let (config, _tmp) = isolated_config();
        assert_eq!(
            enqueue_event(&config, "codex:worker@run1", None, PENDING_TEXT),
            EnqueueOutcome::Enqueued
        );
        assert_eq!(
            enqueue_event(&config, "codex:worker@run2", None, PENDING_TEXT),
            EnqueueOutcome::SuppressedDuplicate
        );
    }

    /// The preview-similarity path of the recent-events check (same agent,
    /// near-identical text) must not swallow an event from another project.
    #[test]
    fn similar_event_from_another_project_is_queued_through_the_real_path() {
        assert!(crate::extract::similarity(PENDING_TEXT, SIMILAR_TEXT) > 0.94);
        let (config, _tmp) = isolated_config();
        // The longer text goes first: the shorter one after it is not a
        // prefix extension, so the similarity rule itself decides.
        assert_eq!(
            enqueue_event(&config, "codex", Some(TEST_PROJECT), SIMILAR_TEXT),
            EnqueueOutcome::Enqueued
        );
        assert_eq!(
            enqueue_event(&config, "codex", Some(OTHER_PROJECT), PENDING_TEXT),
            EnqueueOutcome::Enqueued
        );
        // The same shorter text from the first project is not byte-identical
        // to anything that project sent, only similar: still suppressed.
        assert_eq!(
            enqueue_event(&config, "codex", Some(TEST_PROJECT), PENDING_TEXT),
            EnqueueOutcome::SuppressedDuplicate
        );
        assert_eq!(
            pending_attribution(&config),
            vec![
                ("codex".to_string(), Some(TEST_PROJECT.to_string())),
                ("codex".to_string(), Some(OTHER_PROJECT.to_string())),
            ]
        );
    }

    /// Jobs whose contributors were named by the caller (ingest op, proxy)
    /// stand in for each other only when those contributors are the same.
    #[test]
    fn identical_ingest_from_another_caller_is_queued_again() {
        use crate::store::provenance::{Provenance, ProvenanceOrigin};
        let (config, _tmp) = isolated_config();
        let client = |name: &str| {
            vec![Provenance {
                agent: Some(name.to_string()),
                project: None,
                origin: ProvenanceOrigin::Client,
            }]
        };
        let enqueue = |who: Vec<Provenance>| {
            queue_memory_job_attributed(
                &config,
                MemoryJobMode::Full,
                "ingest_session",
                "mcp",
                MANUAL_INGEST_LABEL.to_string(),
                false,
                95,
                None,
                PENDING_TEXT.to_string(),
                None,
                None,
                who,
            )
            .unwrap()
        };
        assert_eq!(enqueue(client("claude-desktop")), EnqueueOutcome::Enqueued);
        assert_eq!(enqueue(client("cursor")), EnqueueOutcome::Enqueued);
        assert_eq!(
            enqueue(client("cursor")),
            EnqueueOutcome::SuppressedDuplicate
        );
        // A hook event with the same text and label is not covered by them.
        assert_eq!(
            queue_memory_job(
                &config,
                MemoryJobMode::Full,
                "ingest_session",
                "mcp",
                MANUAL_INGEST_LABEL.to_string(),
                false,
                95,
                None,
                PENDING_TEXT.to_string(),
                None,
            )
            .unwrap(),
            EnqueueOutcome::Enqueued
        );
        assert_eq!(pending_jobs(&config).len(), 3);
    }

    #[test]
    fn recent_event_entry_without_a_project_still_deserializes() {
        // A cache line as written before the project was recorded.
        let old = r#"{"items":[{"fingerprint":"f","full_fingerprint":"g","is_full":false,
            "tail_fingerprint":"t","normalized_len":3,"preview":"p","agent_label":"codex",
            "created_at":"2026-12-09T00:00:00Z"}]}"#;
        let state: RecentEventState = serde_json::from_str(old).unwrap();
        assert_eq!(state.items.len(), 1);
        assert_eq!(state.items[0].project, None);
        assert_eq!(state.items[0].provenance, None);
    }

    /// The pending-queue check compares collapsed labels: a second run of
    /// the same subagent type is covered by the first run's pending job.
    #[test]
    fn pending_job_of_the_same_subagent_type_covers_another_run() {
        let (outcome, jobs) = enqueue_similar_to_pending(
            ("claude-code:Explore@a5521bf0", Some(TEST_PROJECT)),
            ("claude-code:Explore@0c9d3e11", Some(TEST_PROJECT)),
        );
        assert_eq!(outcome, EnqueueOutcome::CoveredByPending);
        assert_eq!(jobs.len(), 1);
        // A different subagent type is another contributor.
        let (outcome, jobs) = enqueue_similar_to_pending(
            ("claude-code:Explore@a5521bf0", Some(TEST_PROJECT)),
            ("claude-code:Plan@0c9d3e11", Some(TEST_PROJECT)),
        );
        assert_eq!(outcome, EnqueueOutcome::Enqueued);
        assert_eq!(jobs.len(), 2);
    }

    /// The same through two real enqueue calls.
    #[test]
    fn two_runs_of_one_subagent_type_cover_each_other_through_the_real_path() {
        let (config, _tmp) = isolated_config();
        assert_eq!(
            enqueue_event(
                &config,
                "claude-code:Explore@a5521bf0",
                Some(TEST_PROJECT),
                PENDING_TEXT
            ),
            EnqueueOutcome::Enqueued
        );
        assert_eq!(
            enqueue_event(
                &config,
                "claude-code:Explore@0c9d3e11",
                Some(TEST_PROJECT),
                SIMILAR_TEXT
            ),
            EnqueueOutcome::CoveredByPending
        );
        assert_eq!(pending_jobs(&config).len(), 1);
    }

    #[test]
    fn pending_extension_replaces_a_job_of_the_same_subagent_type() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let path = tmp.path().join("memory_queue");
        let mut job = project_job(MemoryJobMode::Full, None);
        job.agent_label = "claude-code:Explore@a5521bf0".into();
        job.text = "session transcript v1".into();
        std::fs::write(&path, serde_json::to_string(&job).unwrap() + "\n").unwrap();
        let replace = |agent: &str| {
            try_replace_pending_extension(
                &path,
                agent,
                "hook_post",
                "session transcript v1 plus a new turn",
                &MemoryJobMode::Full,
                &None,
                &None,
                None,
                None,
            )
            .unwrap()
        };
        assert_eq!(replace("claude-code:Plan@0c9d3e11"), None);
        assert_eq!(
            replace("claude-code:Explore@0c9d3e11"),
            Some(EnqueueOutcome::Replaced)
        );
    }

    #[test]
    fn cleanup_job_fingerprint_sorts_topics() {
        let a = CleanupJob {
            id: "a".into(),
            topic: None,
            topics: vec!["rmcp".into(), "docker".into()],
            pattern: None,
            all: false,
            exact_topics: false,
            dry_run: false,
            attempts: 0,
            next_attempt_at: None,
            created_at: Utc::now().to_rfc3339(),
        };
        let b = CleanupJob {
            id: "b".into(),
            topic: None,
            topics: vec!["docker".into(), "rmcp".into(), "docker".into()],
            pattern: None,
            all: false,
            exact_topics: false,
            dry_run: false,
            attempts: 0,
            next_attempt_at: None,
            created_at: Utc::now().to_rfc3339(),
        };

        assert_eq!(cleanup_job_fingerprint(&a), cleanup_job_fingerprint(&b));
    }

    #[test]
    fn dedup_job_fingerprint_sorts_pair_ids() {
        let a = DedupJob {
            id: "a".into(),
            existing_id: "old".into(),
            new_id: "new".into(),
            lexical_score: Some(0.62),
            reason: "store_gray_zone".into(),
            attempts: 0,
            next_attempt_at: None,
            created_at: Utc::now().to_rfc3339(),
        };
        let b = DedupJob {
            id: "b".into(),
            existing_id: "new".into(),
            new_id: "old".into(),
            lexical_score: Some(0.62),
            reason: "store_gray_zone".into(),
            attempts: 0,
            next_attempt_at: None,
            created_at: Utc::now().to_rfc3339(),
        };

        assert_eq!(dedup_job_fingerprint(&a), dedup_job_fingerprint(&b));
    }
}
