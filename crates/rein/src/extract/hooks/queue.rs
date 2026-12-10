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

#[derive(Debug, Clone, Serialize)]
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
    pub artifact_id: Option<String>,
    /// Serialized SessionIngest JSON — lets the worker use the full report path.
    pub session_json: Option<String>,
    pub attempts: u32,
    pub next_attempt_at: Option<DateTime<Utc>>,
    pub created_at: String,
    /// Project the hook fired in (`extract/hooks/project.rs`). Absent on jobs
    /// queued before v1.6.0 and on jobs with no known project. A value that
    /// is not a string reads as absent.
    pub project: Option<String>,
    /// Who the memories of this job are recorded for: exactly these entries,
    /// so an empty list records nobody. Every job this build queues has a
    /// list: the hook contributor for a hook job, the entries the caller was
    /// established as for an ingest job, nobody for a proxy job, followed by
    /// the contributors of later events that were dropped or merged in
    /// favour of this job while it was pending (`add_contributors`). A
    /// `hook` or `local` entry is on the list only while the text its
    /// contributor supplied is byte-identical to `text`.
    /// Absent only on jobs queued by a build without this field, which
    /// queued hook, ingest and proxy jobs alike: `agent_label` and `project`
    /// are then recorded with origin `claimed` (`job_contributors`).
    /// `agent_label` stays the `agent:` search keyword either way.
    /// Reading is lenient (`read_contributors`): a value that is not a
    /// list reads as absent, and an entry that is not a JSON object or
    /// cannot be read is left out.
    pub provenance: Option<Vec<crate::store::provenance::Provenance>>,
    /// Whether the event that queued this job, or the last event whose text
    /// replaced the job's text, came from one of rein's own hook entry
    /// points. Every job this build queues says `Some(true)` or
    /// `Some(false)`, and an older line that takes a contributor without a
    /// text change is rewritten with `Some(false)`. Only its presence is
    /// read; no decision depends on its value. Absent on a line an older
    /// build wrote:
    /// without a `provenance` list that is rein 1.5.x; with one it is an
    /// earlier v1.6.0 development build, whose `hook` and `local` entries
    /// are not relied on (`job_contributors`). A value that is not a boolean
    /// reads as absent.
    pub hook_captured: Option<bool>,
}

/// The keys a queue line had before v1.6.0, read as rein 1.5.x read them: a
/// line is a job when these parse, whatever its other keys hold.
#[derive(Deserialize)]
struct MemoryJobCore {
    id: String,
    mode: MemoryJobMode,
    source: String,
    source_label: String,
    agent_label: String,
    is_subagent: bool,
    priority: u8,
    source_query: Option<String>,
    text: String,
    #[serde(default)]
    artifact_id: Option<String>,
    #[serde(default)]
    session_json: Option<String>,
    #[serde(default)]
    attempts: u32,
    #[serde(default)]
    next_attempt_at: Option<DateTime<Utc>>,
    created_at: String,
}

/// One of the keys v1.6.0 added to a queue line, as found on the line.
#[derive(Clone, Copy, Default)]
enum AddedKey<'a> {
    #[default]
    Absent,
    /// The key occurs once; its value is kept unparsed.
    Once(&'a serde_json::value::RawValue),
    /// The key occurs more than once, which reads as absent.
    Repeated,
}

impl<'a> AddedKey<'a> {
    fn seen(&mut self, value: &'a serde_json::value::RawValue) {
        *self = match self {
            AddedKey::Absent => AddedKey::Once(value),
            _ => AddedKey::Repeated,
        };
    }

    /// The value as `T`; `None` when the key is absent or repeated, the
    /// value is `null`, or it does not parse as `T`.
    fn read<T: Deserialize<'a>>(self) -> Option<T> {
        match self {
            AddedKey::Once(raw) => serde_json::from_str::<Option<T>>(raw.get()).ok().flatten(),
            _ => None,
        }
    }
}

/// The three keys v1.6.0 added to a queue line, picked out without parsing
/// their values, so that no value in them can make the line unreadable.
#[derive(Default)]
struct MemoryJobAddedKeys<'a> {
    project: AddedKey<'a>,
    provenance: AddedKey<'a>,
    hook_captured: AddedKey<'a>,
}

impl<'de> Deserialize<'de> for MemoryJobAddedKeys<'de> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Keys;
        impl<'de> serde::de::Visitor<'de> for Keys {
            type Value = MemoryJobAddedKeys<'de>;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a queue line object")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut keys = MemoryJobAddedKeys::default();
                while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                    match key.as_ref() {
                        "project" => keys.project.seen(map.next_value()?),
                        "provenance" => keys.provenance.seen(map.next_value()?),
                        "hook_captured" => keys.hook_captured.seen(map.next_value()?),
                        _ => {
                            map.next_value::<serde::de::IgnoredAny>()?;
                        }
                    }
                }
                Ok(keys)
            }
        }
        deserializer.deserialize_map(Keys)
    }
}

/// Read `provenance`: a JSON list gives its readable entries, anything else
/// reads as an absent field. An entry is read only when it is a JSON object
/// that parses as a contributor; every other entry is left out.
fn read_contributors(key: AddedKey<'_>) -> Option<Vec<crate::store::provenance::Provenance>> {
    let entries: Vec<&serde_json::value::RawValue> = key.read()?;
    Some(
        entries
            .into_iter()
            .filter(|entry| entry.get().trim_start().starts_with('{'))
            .filter_map(|entry| serde_json::from_str(entry.get()).ok())
            .collect(),
    )
}

impl MemoryJob {
    /// Parse one line of the queue file. The line is a job exactly when it
    /// was one for rein 1.5.x (`MemoryJobCore`); `project`, `provenance` and
    /// `hook_captured` are read afterwards, each on its own, and one that
    /// cannot be read (or occurs twice) is absent.
    fn from_line(line: &str) -> serde_json::Result<MemoryJob> {
        let core: MemoryJobCore = serde_json::from_str(line)?;
        let added: MemoryJobAddedKeys<'_> = serde_json::from_str(line).unwrap_or_default();
        Ok(MemoryJob {
            id: core.id,
            mode: core.mode,
            source: core.source,
            source_label: core.source_label,
            agent_label: core.agent_label,
            is_subagent: core.is_subagent,
            priority: core.priority,
            source_query: core.source_query,
            text: core.text,
            artifact_id: core.artifact_id,
            session_json: core.session_json,
            attempts: core.attempts,
            next_attempt_at: core.next_attempt_at,
            created_at: core.created_at,
            project: added.project.read(),
            provenance: read_contributors(added.provenance),
            hook_captured: added.hook_captured.read(),
        })
    }
}

impl<'de> Deserialize<'de> for MemoryJob {
    /// Any JSON value is first taken unparsed and then read with
    /// [`MemoryJob::from_line`], so every reader is equally tolerant.
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = Box::<serde_json::value::RawValue>::deserialize(deserializer)?;
        MemoryJob::from_line(raw.get()).map_err(serde::de::Error::custom)
    }
}

/// The text of a queue line and nothing else, for scans that compare texts.
#[derive(Deserialize)]
struct JobTextView<'a> {
    #[serde(borrow)]
    text: std::borrow::Cow<'a, str>,
}

/// Label the ingest op queues a job under when the caller named no agent.
/// It is a search keyword only and is never recorded as a contributor.
pub const MANUAL_INGEST_LABEL: &str = "manual-ingest";

/// Most contributors one job lists. A `hook` or `local` entry that arrives
/// at a full list takes the place of the most recently added `claimed`
/// entry; every other entry that arrives at a full list is dropped
/// (`push_contributor`).
const MAX_JOB_CONTRIBUTORS: usize = 32;

/// The contributor entries a job's memories are stored with; see
/// [`MemoryJob::provenance`].
fn job_contributors(job: &MemoryJob) -> Vec<crate::store::provenance::Provenance> {
    match (&job.provenance, job.hook_captured) {
        // Already in stored form; listing it again drops a `claimed` entry
        // that a build before that rule left next to a trusted one.
        (Some(entries), Some(_)) => stored_contributors(entries),
        // A list without the capture flag: an earlier v1.6.0 development
        // build wrote the line, and its merge rule could leave a `hook` or
        // `local` entry on text that contributor did not supply.
        (Some(entries), None) => {
            let downgraded: Vec<_> = entries.iter().map(downgraded).collect();
            stored_contributors(&downgraded)
        }
        // Queued by a build that wrote no list. Nothing on the line says
        // whether a hook, an ingest caller or the proxy queued it, so the
        // label is only what the line claims.
        (None, _) => {
            let mut who = hook_contributor(&job.agent_label, job.project.as_deref());
            who.origin = crate::store::provenance::ProvenanceOrigin::Claimed;
            vec![who]
        }
    }
}

/// The contributor of an event one of rein's hook entry points queues: the
/// label and project the hook runtime determined, origin `hook`.
fn hook_contributor(
    agent_label: &str,
    project: Option<&str>,
) -> crate::store::provenance::Provenance {
    let mut who = super::persist::hook_provenance(agent_label, project);
    // The fallback label of an ingest without an agent; nobody goes by
    // that name.
    if agent_label == MANUAL_INGEST_LABEL {
        who.agent = None;
    }
    who
}

/// Origins that say the text was captured on this machine.
fn is_trusted_origin(origin: crate::store::provenance::ProvenanceOrigin) -> bool {
    use crate::store::provenance::ProvenanceOrigin;
    matches!(origin, ProvenanceOrigin::Hook | ProvenanceOrigin::Local)
}

/// `who` with a trusted origin replaced by `claimed`.
fn downgraded(who: &crate::store::provenance::Provenance) -> crate::store::provenance::Provenance {
    let mut who = who.clone();
    if is_trusted_origin(who.origin) {
        who.origin = crate::store::provenance::ProvenanceOrigin::Claimed;
    }
    who
}

/// Append `who` in its stored form (collapsed agent label, trimmed project)
/// unless it names nobody or is already listed with the same origin. A
/// `claimed` entry is not listed next to a `hook` or `local` entry for the
/// same agent and project: it is skipped when one is there and removed when
/// one arrives. At a
/// full list a `hook` or `local` entry replaces the last `claimed` entry in
/// list order, when there is one; any other entry is dropped. List order is
/// the order of arrival, except that a text replace puts the new text's
/// contributors first and the replaced text's right after them
/// (`add_contributors`), so the entry replaced is the newest `claimed` one
/// that did not supply a text the job held, and one that did only when no
/// other `claimed` entry is left.
fn push_contributor(
    list: &mut Vec<crate::store::provenance::Provenance>,
    who: &crate::store::provenance::Provenance,
) {
    let (agent, project) = who.normalized();
    if agent.is_empty() && project.is_empty() {
        return;
    }
    let known = list.iter().any(|have| {
        have.origin == who.origin && have.normalized() == (agent.clone(), project.clone())
    });
    if known {
        return;
    }
    use crate::store::provenance::ProvenanceOrigin;
    let same_pair = |have: &crate::store::provenance::Provenance| {
        have.normalized() == (agent.clone(), project.clone())
    };
    if is_trusted_origin(who.origin) {
        list.retain(|have| !(have.origin == ProvenanceOrigin::Claimed && same_pair(have)));
    } else if who.origin == ProvenanceOrigin::Claimed
        && list
            .iter()
            .any(|have| is_trusted_origin(have.origin) && same_pair(have))
    {
        return;
    }
    if list.len() >= MAX_JOB_CONTRIBUTORS {
        let newest_claimed = list
            .iter()
            .rposition(|have| have.origin == crate::store::provenance::ProvenanceOrigin::Claimed);
        match newest_claimed {
            Some(at) if is_trusted_origin(who.origin) => {
                list.remove(at);
            }
            _ => return,
        }
    }
    list.push(crate::store::provenance::Provenance {
        agent: Some(agent).filter(|agent| !agent.is_empty()),
        project: Some(project).filter(|project| !project.is_empty()),
        origin: who.origin,
    });
}

/// The list a new job is queued with: `entries` in their stored form,
/// without duplicates, capped.
fn stored_contributors(
    entries: &[crate::store::provenance::Provenance],
) -> Vec<crate::store::provenance::Provenance> {
    let mut list = Vec::with_capacity(entries.len().min(MAX_JOB_CONTRIBUTORS));
    for who in entries {
        push_contributor(&mut list, who);
    }
    list
}

/// An event on its way into the queue, as far as merging its contributors
/// into a pending job is concerned.
#[derive(Clone, Copy)]
struct IncomingEvent<'a> {
    /// Who the event would be recorded for if it were queued on its own.
    contributors: &'a [crate::store::provenance::Provenance],
    /// Whether one of rein's hook entry points queued it.
    hook_captured: bool,
    /// The event's text, after secret redaction.
    text: &'a str,
}

/// How a pending job stands in for an incoming event.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StandIn {
    /// The event was dropped; the job's text is what gets extracted.
    KeepsOwnText,
    /// The job's text is being replaced by the event's longer text.
    TakesEventText,
}

/// Add the contributors of an event that `job` stands in for (the event was
/// suppressed as its duplicate, covered by it, or replaces its text). A
/// `hook` or `local` entry says its contributor supplied the text, so an
/// entry keeps such an origin only when the text its contributor supplied is
/// byte-identical to the text the job ends up with:
///
/// - the job keeps its own text: the event's entries are added unchanged
///   when the event's text is byte-identical to the job's, otherwise its
///   `hook` / `local` entries are added as `claimed`;
/// - the job takes the event's text: the event's entries come first,
///   unchanged, then the job's `hook` / `local` entries turned into
///   `claimed`, then the job's other entries in the order they had, and
///   `hook_captured` becomes the event's value.
///
/// Entries that name nobody are skipped, entries that are equal (after a
/// downgrade too) are listed once, a `claimed` entry that a `hook` or
/// `local` entry for the same agent and project covers is not listed, and
/// the list is capped (`push_contributor`). A job that changes is written with a list and with
/// `hook_captured` set. Returns whether the job changed; the job's label,
/// project, text and retry state are never touched. Call it before replacing
/// the job's text.
fn add_contributors(job: &mut MemoryJob, incoming: IncomingEvent<'_>, stand_in: StandIn) -> bool {
    // The job's entries in stored form: a line an older build wrote holds
    // the raw label.
    let before = stored_contributors(&job_contributors(job));
    let (list, hook_captured) = match stand_in {
        StandIn::KeepsOwnText => {
            let same_text = job.text == incoming.text;
            let mut list = before.clone();
            for who in incoming.contributors {
                if same_text {
                    push_contributor(&mut list, who);
                } else {
                    push_contributor(&mut list, &downgraded(who));
                }
            }
            (list, job.hook_captured.unwrap_or(false))
        }
        StandIn::TakesEventText => {
            let mut list = Vec::with_capacity(before.len() + incoming.contributors.len());
            for who in incoming.contributors {
                push_contributor(&mut list, who);
            }
            // Whoever supplied the replaced text comes next, so that at a
            // full list an unrelated entry is the one that no longer fits.
            for who in before.iter().filter(|who| is_trusted_origin(who.origin)) {
                push_contributor(&mut list, &downgraded(who));
            }
            for who in before.iter().filter(|who| !is_trusted_origin(who.origin)) {
                push_contributor(&mut list, who);
            }
            (list, incoming.hook_captured)
        }
    };
    let flag_changed =
        stand_in == StandIn::TakesEventText && job.hook_captured != Some(hook_captured);
    let changed = list != before || flag_changed;
    if changed {
        job.provenance = Some(list);
        job.hook_captured = Some(hook_captured);
    }
    changed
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
    /// 2000-char preview `fingerprint`). Used for the cross-agent-label exact
    /// duplicate check so a shared preamble with a differing tail cannot
    /// false-suppress a distinct event. `#[serde(default)]` → legacy cache
    /// rows deserialize to "" and never cross-match.
    #[serde(default)]
    full_fingerprint: String,
    /// v0.37 hook-dup fix: whether the event was queued as a Full extraction.
    /// The cross-agent exact-duplicate path must NOT let an incoming Full job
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
        QueuedBy::Hook,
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
        QueuedBy::Caller(contributors),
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
        QueuedBy::Hook,
    )
}

/// Which kind of entry point queues a job.
enum QueuedBy {
    /// One of rein's own hooks: the text was captured on this machine and
    /// the contributor is the hook's label and project.
    Hook,
    /// The ingest op or the proxy, with the contributors the caller of the
    /// queue function established.
    Caller(Vec<crate::store::provenance::Provenance>),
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
    queued_by: QueuedBy,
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
        // Who this event would be recorded for if it is queued. When a
        // pending job stands in for it instead, these names are merged
        // into that job (`add_contributors`); who sent the text never
        // decides whether it is extracted again.
        let (entries, hook_captured) = match queued_by {
            QueuedBy::Hook => (
                vec![hook_contributor(&agent_label, project.as_deref())],
                true,
            ),
            QueuedBy::Caller(entries) => (entries, false),
        };
        let contributors = stored_contributors(&entries);
        let incoming = IncomingEvent {
            contributors: &contributors,
            hook_captured,
            text: &text,
        };
        let verdict = suppress_duplicate_event(
            config,
            source,
            &agent_label,
            is_subagent,
            matches!(mode, MemoryJobMode::Full),
            source_query.as_deref(),
            &text,
        )?;
        if verdict == SuppressVerdict::Duplicate {
            // The earlier capture may still be waiting in the queue; when
            // it has already been drained the event is dropped as before
            // and its contributor is not recorded.
            // Crediting never changes what happens to the event.
            if credit_pending_duplicate(&path, incoming).is_err() {
                tracing::debug!("hook queue: could not credit a suppressed duplicate");
            }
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
                incoming,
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
            let mut lines: Vec<String> = queue_content.lines().map(str::to_string).collect();
            let oldest_checked = lines.len().saturating_sub(50);
            for idx in (oldest_checked..lines.len()).rev() {
                if let Ok(mut existing) = MemoryJob::from_line(&lines[idx]) {
                    // Don't suppress a Full job if existing is Quick.
                    if is_full && matches!(existing.mode, MemoryJobMode::Quick) {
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
                        // The pending job now also answers for this event's
                        // contributors.
                        // A failure to write them down leaves the event
                        // covered all the same.
                        if add_contributors(&mut existing, incoming, StandIn::KeepsOwnText) {
                            let written = serde_json::to_string(&existing)
                                .map_err(anyhow::Error::from)
                                .and_then(|line| {
                                    lines[idx] = line;
                                    rewrite_queue_lines(&path, &lines)
                                });
                            if written.is_err() {
                                tracing::debug!("hook queue: could not credit a covered event");
                            }
                        }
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
            provenance: Some(contributors),
            hook_captured: Some(hook_captured),
        };
        append_jsonl(&path, &serde_json::to_string(&job)?)?;
        Ok(EnqueueOutcome::Enqueued)
    })
}

/// v1.2 audit F2: replace a still-pending job that the incoming text strictly
/// extends (same exact agent label + same source, pending text is a byte
/// prefix of the incoming text — the growing-transcript shape). Keeps the pending job's queue position, id, agent label and
/// project but swaps in the longer text, the latest artifact id and session
/// payload, and resets the retry counters (the content changed). The
/// project is not compared; the contributors of `incoming` are put in front
/// of the job's list with their origins, the `hook` and `local` entries the
/// job had become `claimed`, and the job's `hook_captured` becomes the
/// event's (`add_contributors`). Returns
/// Ok(None) when nothing pending matches. Caller holds the queue advisory
/// lock.
#[allow(clippy::too_many_arguments)]
fn try_replace_pending_extension(
    path: &std::path::Path,
    agent_label: &str,
    source: &str,
    text: &str,
    mode: &MemoryJobMode,
    artifact_id: &Option<String>,
    session_json: &Option<String>,
    incoming: IncomingEvent<'_>,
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
        let Ok(existing) = MemoryJob::from_line(&lines[idx]) else {
            continue;
        };
        if existing.agent_label != agent_label || existing.source != source {
            continue;
        }
        if existing.text.len() < text.len() && text.starts_with(&existing.text) {
            let mut updated = existing;
            add_contributors(&mut updated, incoming, StandIn::TakesEventText);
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
    if replaced_at.is_none() {
        return Ok(None);
    }
    rewrite_queue_lines(path, &lines)?;
    Ok(Some(EnqueueOutcome::Replaced))
}

/// Replace the queue file with `lines`. Caller holds the queue advisory lock.
fn rewrite_queue_lines(path: &std::path::Path, lines: &[String]) -> anyhow::Result<()> {
    // Atomic rewrite (tmp + rename), mirroring save_recent_events. Not
    // synced to disk, as before v1.6.0: this runs under the enqueue lock.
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
    Ok(())
}

/// An event was just suppressed as a duplicate of a recent one. When the
/// capture it repeats is still pending, add the event's contributors to that
/// job. The recent-events entry that matched carries no job id (and may have
/// been written by another suppressed event), so the job is found by its
/// text, and only by byte comparison: the newest pending job with the same
/// text, else the newest whose text extends the event's text (a later
/// snapshot replaced the job's text), else the newest whose text the event's
/// text extends. A job that merely resembles the event is left alone — it
/// may be another agent's. Does nothing when no pending job matches: the
/// earlier capture was already drained. The scan reads only the text of each
/// line, parses the one matching line as a job, and leaves the file alone
/// when the job's list does not change. Caller holds the queue advisory
/// lock; an error only means nobody was credited.
fn credit_pending_duplicate(
    path: &std::path::Path,
    incoming: IncomingEvent<'_>,
) -> anyhow::Result<()> {
    let text = incoming.text;
    if incoming.contributors.is_empty() {
        return Ok(());
    }
    let queue_content = match std::fs::read_to_string(path) {
        Ok(content) => content,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.into()),
    };
    if queue_content.is_empty() {
        return Ok(());
    }
    // Only the text of each line is read here; the one line that matches
    // is parsed as a job. A line with a matching text that is not a job is
    // passed over.
    let lines: Vec<&str> = queue_content.lines().collect();
    let mut texts: Vec<Option<JobTextView<'_>>> = lines
        .iter()
        .map(|line| serde_json::from_str(line).ok())
        .collect();
    let (idx, mut job) = loop {
        let newest = |matches: &dyn Fn(&str) -> bool| {
            (0..texts.len())
                .rev()
                .find(|&idx| texts[idx].as_ref().is_some_and(|view| matches(&view.text)))
        };
        let found = newest(&|have| have == text)
            .or_else(|| newest(&|have| have.len() > text.len() && have.starts_with(text)))
            .or_else(|| {
                newest(&|have| {
                    !have.is_empty() && have.len() < text.len() && text.starts_with(have)
                })
            });
        let Some(idx) = found else {
            return Ok(());
        };
        match MemoryJob::from_line(lines[idx]) {
            Ok(job) => break (idx, job),
            Err(_) => texts[idx] = None,
        }
    };
    if add_contributors(&mut job, incoming, StandIn::KeepsOwnText) {
        let rewritten = serde_json::to_string(&job)?;
        let mut lines: Vec<String> = lines.into_iter().map(str::to_string).collect();
        lines[idx] = rewritten;
        rewrite_queue_lines(path, &lines)?;
    }
    Ok(())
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

/// Whether the database of this config is a hub, on which no queue worker
/// does anything: a hub stores only what devices upload, so a queued job
/// stays in its file, unclaimed, and no model is called for it. Asked
/// before the queue is claimed. A database that cannot be opened is not
/// held back here (the job fails on its own, as before); one that opens
/// but cannot answer counts as a hub.
fn hub_runs_no_worker(config: &ReinConfig) -> bool {
    match config.open_store() {
        Ok(store) => !matches!(crate::hub::server::is_hub(store.conn()), Ok(false)),
        Err(_) => false,
    }
}

pub async fn drain_merge_refinement_queue(config: &ReinConfig) -> anyhow::Result<u32> {
    if hub_runs_no_worker(config) {
        return Ok(0);
    }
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
    if hub_runs_no_worker(config) {
        return Ok(0);
    }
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
    if hub_runs_no_worker(config) {
        return Ok(0);
    }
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
    if hub_runs_no_worker(config) {
        return Ok(0);
    }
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
        .filter_map(|line| MemoryJob::from_line(line).ok())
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

pub(crate) fn queue_path(config: &ReinConfig) -> std::path::PathBuf {
    project_scoped_path(config, "memory_queue")
}

pub(crate) fn inflight_path(config: &ReinConfig) -> std::path::PathBuf {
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
        .any(|line| match MemoryJob::from_line(line) {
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

pub(crate) fn dedup_queue_path(config: &ReinConfig) -> std::path::PathBuf {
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

/// How many jobs wait in, or were claimed from, the four file queues of
/// this config's database (memory, cleanup, dedup, merge refinement): the
/// non-blank lines of each queue file and of its inflight file. A file that
/// does not exist holds none; one that cannot be read is an error. Reads
/// only (the queue directory itself is created when missing, as by every
/// path helper here). Session buffers that were not flushed into the queue
/// yet are not counted.
pub(crate) fn pending_job_lines(config: &ReinConfig) -> anyhow::Result<usize> {
    let mut lines = 0;
    for path in [
        queue_path(config),
        inflight_path(config),
        cleanup_queue_path(config),
        cleanup_inflight_path(config),
        dedup_queue_path(config),
        dedup_inflight_path(config),
        merge_refinement_queue_path(config),
        merge_refinement_inflight_path(config),
    ] {
        lines += count_jsonl_lines_checked(&path)?;
    }
    Ok(lines)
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

/// Chars of normalized event text the recent-events preview keeps.
const RECENT_EVENT_PREVIEW_CHARS: usize = 2000;

fn suppress_duplicate_event(
    config: &ReinConfig,
    source: &str,
    agent_label: &str,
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
    const PREVIEW_CHARS: usize = RECENT_EVENT_PREVIEW_CHARS;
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
    // Byte-identical text across agent labels within the window can only be a
    // double-capture, never two independent observations. Who sent it is
    // not compared here or below: the caller adds a suppressed event's
    // contributors to the pending job it repeats (`credit_pending_duplicate`).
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
        // FULL-content, cross-agent exact match: catches the post-flush + stop
        // re-queue of identical buffered content even when the two firings
        // carry different hook sources / agent labels. Hashing the full text
        // (not the truncated preview) means a shared preamble with a differing
        // tail cannot false-suppress a distinct event. Guarded on non-empty so
        // legacy cache rows (no `full_fingerprint`) never cross-match.
        if !item.full_fingerprint.is_empty() && item.full_fingerprint == full_fingerprint {
            saw_duplicate = true;
            break;
        }
        // Within-agent path: truncated-preview fingerprint + fuzzy similarity,
        // scoped to the same agent so genuinely distinct agents' similar
        // content is not cross-suppressed.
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
        // cross-agent exact-dup check (which keys off the raw full fingerprint)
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
        // to the same text, so the cross-agent exact path MUST hash raw bytes.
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
        let v1 = suppress_duplicate_event(&config, "hook_stop", "main", false, true, None, &first)
            .unwrap();
        assert_eq!(v1, SuppressVerdict::New);
        let v2 = suppress_duplicate_event(&config, "hook_stop", "main", false, true, None, &second)
            .unwrap();
        assert_eq!(
            v2,
            SuppressVerdict::New,
            "a different conclusion is a different event"
        );
        // An exact re-send is still a duplicate.
        let v3 = suppress_duplicate_event(&config, "hook_stop", "main", false, true, None, &second)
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

        let v1 = suppress_duplicate_event(&config, "hook_stop", "main", false, true, None, &base)
            .unwrap();
        assert_eq!(v1, SuppressVerdict::New);

        let v2 = suppress_duplicate_event(&config, "hook_stop", "main", false, true, None, &base)
            .unwrap();
        assert_eq!(
            v2,
            SuppressVerdict::Duplicate,
            "identical re-send stays duplicate"
        );

        let v3 =
            suppress_duplicate_event(&config, "hook_stop", "main", false, true, None, &extended)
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
            hook_captured: Some(false),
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
            IncomingEvent {
                contributors: &[],
                hook_captured: false,
                text: "session transcript v1 plus a new turn",
            },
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
            IncomingEvent {
                contributors: &[],
                hook_captured: false,
                text: "a completely different document",
            },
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
            provenance: Some(vec![super::super::persist::hook_provenance(
                "codex", project,
            )]),
            hook_captured: Some(true),
        }
    }

    /// Give a hook job from `project_job` another agent label.
    fn relabel(job: &mut MemoryJob, agent: &str) {
        job.agent_label = agent.to_string();
        job.provenance = Some(vec![super::super::persist::hook_provenance(
            agent,
            job.project.as_deref(),
        )]);
    }

    /// A job as rein 1.5.x wrote it: no contributor list, no capture flag.
    fn old_format_job(mode: MemoryJobMode, project: Option<&str>) -> MemoryJob {
        let mut value = serde_json::to_value(project_job(mode, project)).unwrap();
        let fields = value.as_object_mut().unwrap();
        fields.remove("provenance");
        fields.remove("hook_captured");
        serde_json::from_value(value).unwrap()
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
        relabel(&mut job, pending.0);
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

    /// `(agent, project, origin)` of everyone the job's memories would be
    /// recorded for, sorted.
    fn job_triples(job: &MemoryJob) -> Vec<(String, String, String)> {
        let mut out: Vec<_> = job_contributors(job)
            .iter()
            .filter(|who| !who.is_empty())
            .map(|who| {
                let (agent, project) = who.normalized();
                (agent, project, who.origin.as_str().to_string())
            })
            .collect();
        out.sort();
        out
    }

    fn sorted(mut triples: Vec<(String, String, String)>) -> Vec<(String, String, String)> {
        triples.sort();
        triples
    }

    fn only_pending_job(config: &ReinConfig) -> MemoryJob {
        let mut jobs = pending_jobs(config);
        assert_eq!(jobs.len(), 1, "exactly one job is pending");
        jobs.remove(0)
    }

    /// Two runs of one subagent type have different exact labels, so the
    /// recent-events check lets the second through and the pending-queue
    /// check decides: one job, as before, now naming both projects. The
    /// job keeps the first run's text, which the second run did not supply,
    /// so the second is named as `claimed`.
    #[test]
    fn similar_event_from_another_project_joins_the_pending_job() {
        assert!(crate::extract::similarity(PENDING_TEXT, SIMILAR_TEXT) > 0.85);
        for (first, second) in [
            (Some(TEST_PROJECT), Some(OTHER_PROJECT)),
            (Some(TEST_PROJECT), None),
            (None, Some(OTHER_PROJECT)),
        ] {
            let (config, _tmp) = isolated_config();
            assert_eq!(
                enqueue_event(&config, "codex:worker@run1", first, PENDING_TEXT),
                EnqueueOutcome::Enqueued
            );
            assert_eq!(
                enqueue_event(&config, "codex:worker@run2", second, SIMILAR_TEXT),
                EnqueueOutcome::CoveredByPending
            );
            let job = only_pending_job(&config);
            // The surviving job keeps its own label, project and text.
            assert_eq!(job.agent_label, "codex:worker@run1");
            assert_eq!(job.project.as_deref(), first);
            assert_eq!(job.text, PENDING_TEXT);
            assert_eq!(
                job_triples(&job),
                sorted(vec![
                    triple("codex:worker", first.unwrap_or(""), "hook"),
                    triple("codex:worker", second.unwrap_or(""), "claimed"),
                ])
            );
        }
    }

    /// Both events come from hooks, but the job keeps the first one's text:
    /// the second agent is named as `claimed`, in the queue file and in the
    /// stored rows. Only a byte-identical event keeps `hook`.
    #[test]
    fn similar_event_from_another_agent_joins_the_pending_job_as_claimed() {
        let (config, _tmp) = isolated_config();
        assert_eq!(
            enqueue_event(&config, "codex", Some(TEST_PROJECT), PENDING_TEXT),
            EnqueueOutcome::Enqueued
        );
        assert_eq!(
            enqueue_event(&config, "claude-code", Some(TEST_PROJECT), SIMILAR_TEXT),
            EnqueueOutcome::CoveredByPending
        );
        let job = only_pending_job(&config);
        assert_eq!(job.agent_label, "codex");
        assert_eq!(job.project.as_deref(), Some(TEST_PROJECT));
        assert_eq!(job.text, PENDING_TEXT);
        assert_eq!(job.hook_captured, Some(true));
        let expected = vec![
            triple("claude-code", TEST_PROJECT, "claimed"),
            triple("codex", TEST_PROJECT, "hook"),
        ];
        assert_eq!(job_triples(&job), expected);
        persist_quick_job(&config, &job, vec![docker_item()]).unwrap();
        assert_eq!(single_memory_rows(&config), expected);

        // The same agent label seen in another project only (two runs of one
        // subagent type), similar text: `claimed` as well.
        let (config, _tmp) = isolated_config();
        enqueue_event(
            &config,
            "codex:worker@run1",
            Some(TEST_PROJECT),
            PENDING_TEXT,
        );
        assert_eq!(
            enqueue_event(
                &config,
                "codex:worker@run2",
                Some(OTHER_PROJECT),
                SIMILAR_TEXT
            ),
            EnqueueOutcome::CoveredByPending
        );
        let job = only_pending_job(&config);
        let expected = vec![
            triple("codex:worker", OTHER_PROJECT, "claimed"),
            triple("codex:worker", TEST_PROJECT, "hook"),
        ];
        assert_eq!(job_triples(&job), expected);
        persist_quick_job(&config, &job, vec![docker_item()]).unwrap();
        assert_eq!(single_memory_rows(&config), expected);

        // Byte-identical text is the second agent's own text too.
        let (config, _tmp) = isolated_config();
        enqueue_event(&config, "codex", Some(TEST_PROJECT), PENDING_TEXT);
        assert_eq!(
            enqueue_event(&config, "claude-code", Some(OTHER_PROJECT), PENDING_TEXT),
            EnqueueOutcome::SuppressedDuplicate
        );
        let job = only_pending_job(&config);
        let expected = vec![
            triple("claude-code", OTHER_PROJECT, "hook"),
            triple("codex", TEST_PROJECT, "hook"),
        ];
        assert_eq!(job_triples(&job), expected);
        persist_quick_job(&config, &job, vec![docker_item()]).unwrap();
        assert_eq!(single_memory_rows(&config), expected);
    }

    /// `(agent, project, origin)` of the rows of the one stored memory, read
    /// with `provenance_for`, sorted.
    fn single_memory_rows(config: &ReinConfig) -> Vec<(String, String, String)> {
        let store = config.open_store().unwrap();
        let ids: Vec<String> = {
            let mut stmt = store.conn().prepare("SELECT id FROM memories").unwrap();
            let rows = stmt.query_map([], |r| r.get(0)).unwrap();
            rows.map(|r| r.unwrap()).collect()
        };
        assert_eq!(ids.len(), 1, "exactly one memory is stored");
        sorted(
            store
                .provenance_for(&ids[0])
                .unwrap()
                .into_iter()
                .map(|row| (row.agent, row.project, row.origin))
                .collect(),
        )
    }

    /// A caller-attributed event (the ingest op) that a pending hook job
    /// covers adds the names it came with to the hook job's own contributor.
    #[test]
    fn ingest_covered_by_a_pending_hook_job_adds_its_contributors() {
        use crate::store::provenance::{Provenance, ProvenanceOrigin};
        let (config, _tmp) = isolated_config();
        let outcome = queue_memory_job(
            &config,
            MemoryJobMode::Full,
            "hook_stop",
            "source:main-agent",
            "codex".to_string(),
            false,
            95,
            None,
            PENDING_TEXT.to_string(),
            Some(TEST_PROJECT.to_string()),
        )
        .unwrap();
        assert_eq!(outcome, EnqueueOutcome::Enqueued);
        assert_eq!(
            only_pending_job(&config).provenance,
            Some(vec![super::super::persist::hook_provenance(
                "codex",
                Some(TEST_PROJECT)
            )])
        );
        let outcome = queue_memory_job_attributed(
            &config,
            MemoryJobMode::Full,
            "ingest_session",
            "mcp",
            MANUAL_INGEST_LABEL.to_string(),
            false,
            95,
            None,
            SIMILAR_TEXT.to_string(),
            None,
            None,
            vec![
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
            ],
        )
        .unwrap();
        assert_eq!(outcome, EnqueueOutcome::CoveredByPending);
        let job = only_pending_job(&config);
        assert_eq!(job.source, "hook_stop");
        assert_eq!(job.agent_label, "codex");
        assert_eq!(
            job_triples(&job),
            vec![
                triple("claude-desktop", "", "client"),
                triple("codex", "", "claimed"),
                triple("codex", TEST_PROJECT, "hook"),
            ]
        );
    }

    /// The proxy names nobody. Whichever of the two captures of one turn
    /// arrives first, there is one job. A pending hook job keeps its `hook`
    /// entry; a pending proxy job holds text the proxy relayed, so the hook
    /// contributor whose similar event it covers is only `claimed` there.
    #[test]
    fn proxy_and_hook_captures_of_one_turn_share_a_job() {
        let dropped = |outcome: EnqueueOutcome| {
            matches!(
                outcome,
                EnqueueOutcome::CoveredByPending | EnqueueOutcome::SuppressedDuplicate
            )
        };
        // Hook first, proxy second.
        let (config, _tmp) = isolated_config();
        assert_eq!(
            enqueue_event(&config, "codex", Some(TEST_PROJECT), SIMILAR_TEXT),
            EnqueueOutcome::Enqueued
        );
        let outcome =
            crate::proxy::extract::queue_proxy_response(&config, None, PENDING_TEXT.to_string())
                .unwrap();
        assert!(dropped(outcome), "got {outcome:?}");
        let job = only_pending_job(&config);
        assert_eq!(job.source, "hook_post");
        assert_eq!(
            job_triples(&job),
            vec![triple("codex", TEST_PROJECT, "hook")]
        );

        // Proxy first, hook second.
        let (config, _tmp) = isolated_config();
        let outcome =
            crate::proxy::extract::queue_proxy_response(&config, None, SIMILAR_TEXT.to_string())
                .unwrap();
        assert_eq!(outcome, EnqueueOutcome::Enqueued);
        let outcome = enqueue_event(&config, "codex", Some(TEST_PROJECT), PENDING_TEXT);
        assert!(dropped(outcome), "got {outcome:?}");
        let job = only_pending_job(&config);
        assert_eq!(job.source, "proxy_response");
        assert_eq!(job.project, None);
        assert_eq!(job.hook_captured, Some(false));
        assert_eq!(
            job_triples(&job),
            vec![triple("codex", TEST_PROJECT, "claimed")]
        );
        persist_quick_job(&config, &job, vec![docker_item()]).unwrap();
        assert_eq!(
            all_contributors(&config),
            vec![triple("codex", TEST_PROJECT, "claimed")]
        );
    }

    /// A contributor who is already on the pending job is not listed again,
    /// through either the recent-events check or the pending-queue check.
    /// The one whose text was merely similar is `claimed`.
    #[test]
    fn the_same_contributor_is_listed_once() {
        let (config, _tmp) = isolated_config();
        let project = Some(TEST_PROJECT);
        assert_eq!(
            enqueue_event(&config, "codex", project, PENDING_TEXT),
            EnqueueOutcome::Enqueued
        );
        for _ in 0..2 {
            assert_eq!(
                enqueue_event(&config, "claude-code", project, PENDING_TEXT),
                EnqueueOutcome::SuppressedDuplicate
            );
        }
        assert_eq!(
            enqueue_event(&config, "gemini", project, SIMILAR_TEXT),
            EnqueueOutcome::CoveredByPending
        );
        assert_eq!(
            enqueue_event(&config, "gemini", project, SIMILAR_TEXT),
            EnqueueOutcome::SuppressedDuplicate
        );
        // The pending job's own contributor arriving again adds nothing.
        assert_eq!(
            enqueue_event(&config, "codex", project, PENDING_TEXT),
            EnqueueOutcome::SuppressedDuplicate
        );
        let job = only_pending_job(&config);
        assert_eq!(job.provenance.as_ref().map(Vec::len), Some(3));
        assert_eq!(
            job_triples(&job),
            vec![
                triple("claude-code", TEST_PROJECT, "hook"),
                triple("codex", TEST_PROJECT, "hook"),
                triple("gemini", TEST_PROJECT, "claimed"),
            ]
        );
    }

    /// The worker records every contributor a merged job lists.
    #[test]
    fn persisting_a_merged_job_records_every_contributor() {
        let (config, _tmp) = isolated_config();
        assert_eq!(
            enqueue_event(&config, "codex", Some(TEST_PROJECT), PENDING_TEXT),
            EnqueueOutcome::Enqueued
        );
        assert_eq!(
            enqueue_event(&config, "claude-code", Some(OTHER_PROJECT), PENDING_TEXT),
            EnqueueOutcome::SuppressedDuplicate
        );
        let job = only_pending_job(&config);
        assert_eq!(
            persist_quick_job(&config, &job, vec![docker_item()]).unwrap(),
            1
        );
        let store = config.open_store().unwrap();
        let id: String = store
            .conn()
            .query_row("SELECT id FROM memories", [], |r| r.get(0))
            .unwrap();
        let rows: Vec<_> = store
            .provenance_for(&id)
            .unwrap()
            .into_iter()
            .map(|row| (row.agent, row.project, row.origin))
            .collect();
        assert_eq!(
            sorted(rows),
            vec![
                triple("claude-code", OTHER_PROJECT, "hook"),
                triple("codex", TEST_PROJECT, "hook"),
            ]
        );
    }

    /// A hook job queued by this build records its hook contributor; the
    /// same job without a contributor list (an older build wrote it) can no
    /// longer be told apart from an ingest or proxy job of that build, so
    /// its label is recorded as `claimed`.
    #[test]
    fn a_job_without_a_contributor_list_records_its_label_as_claimed() {
        let rows_for = |job: MemoryJob| {
            let (config, _tmp) = isolated_config();
            persist_quick_job(&config, &job, vec![docker_item()]).unwrap();
            all_contributors(&config)
        };
        let mut job = project_job(MemoryJobMode::Quick, Some(TEST_PROJECT));
        relabel(&mut job, "Codex:Worker@run1");
        assert_eq!(
            rows_for(job),
            vec![triple("codex:worker", TEST_PROJECT, "hook")]
        );
        let mut old = old_format_job(MemoryJobMode::Quick, Some(TEST_PROJECT));
        old.agent_label = "Codex:Worker@run1".to_string();
        assert_eq!(old.hook_captured, None);
        assert_eq!(
            rows_for(old),
            vec![triple("codex:worker", TEST_PROJECT, "claimed")]
        );
    }

    /// Accepted limit: once the earlier job has left the queue file, a
    /// repeat inside the fingerprint window is dropped as before and its
    /// contributor is not recorded anywhere.
    #[test]
    fn identical_event_after_the_first_job_left_the_queue_is_suppressed() {
        let (config, _tmp) = isolated_config();
        assert_eq!(
            enqueue_event(&config, "codex", Some(TEST_PROJECT), PENDING_TEXT),
            EnqueueOutcome::Enqueued
        );
        std::fs::remove_file(queue_path(&config)).unwrap();
        assert_eq!(
            enqueue_event(&config, "claude-code", Some(OTHER_PROJECT), PENDING_TEXT),
            EnqueueOutcome::SuppressedDuplicate
        );
        assert!(pending_jobs(&config).is_empty());
        // The same with a queue that holds only an unrelated job.
        assert_eq!(
            enqueue_event(
                &config,
                "codex",
                Some(TEST_PROJECT),
                "Rotating the database credentials takes two steps and a restart."
            ),
            EnqueueOutcome::Enqueued
        );
        assert_eq!(
            enqueue_event(&config, "gemini", Some(OTHER_PROJECT), PENDING_TEXT),
            EnqueueOutcome::SuppressedDuplicate
        );
        let job = only_pending_job(&config);
        assert_eq!(
            job_triples(&job),
            vec![triple("codex", TEST_PROJECT, "hook")]
        );
    }

    #[test]
    fn similar_events_from_the_same_agent_and_project_are_still_collapsed() {
        for project in [Some(TEST_PROJECT), None] {
            let (outcome, jobs) =
                enqueue_similar_to_pending(("codex", project), ("codex", project));
            assert_eq!(outcome, EnqueueOutcome::CoveredByPending);
            assert_eq!(jobs.len(), 1);
            assert_eq!(jobs[0].text, PENDING_TEXT);
            // The dropped event's sender is already listed as `hook` for
            // this project, which covers the `claimed` entry it would get.
            assert_eq!(
                job_triples(&jobs[0]),
                vec![triple("codex", project.unwrap_or(""), "hook")]
            );
        }
    }

    /// The longer text is what the second firing captured, in the other
    /// project: its entry is `hook`, and the entry of the firing whose text
    /// was replaced becomes `claimed`.
    #[test]
    fn extension_from_another_project_replaces_the_pending_job_and_downgrades_the_old_entry() {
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
        let first_id = only_pending_job(&config).id;
        // Same agent and source, a strict extension of the pending text,
        // fired in another project: still the one growing document.
        assert_eq!(enqueue(&extended, OTHER_PROJECT), EnqueueOutcome::Replaced);

        let job = only_pending_job(&config);
        assert_eq!(job.id, first_id);
        assert_eq!(job.text, extended);
        // The pending job's own project stays; the other one is a contributor.
        assert_eq!(job.project.as_deref(), Some(TEST_PROJECT));
        assert_eq!(job.hook_captured, Some(true));
        let expected = vec![
            triple("codex", OTHER_PROJECT, "hook"),
            triple("codex", TEST_PROJECT, "claimed"),
        ];
        assert_eq!(job_triples(&job), expected);
        // The author of the surviving text is listed first.
        assert_eq!(
            job.provenance.as_ref().unwrap()[0],
            super::super::persist::hook_provenance("codex", Some(OTHER_PROJECT))
        );
        let (scratch, _scratch_tmp) = isolated_config();
        persist_full_job(&scratch, &job, docker_result()).unwrap();
        assert_eq!(single_memory_rows(&scratch), expected);

        // A further extension from the first project: that firing's entry is
        // `hook` again, which covers the `claimed` one its replaced text left.
        let extended_more = format!("{extended}User: also pin the MSRV.\n");
        assert_eq!(
            enqueue(&extended_more, TEST_PROJECT),
            EnqueueOutcome::Replaced
        );
        let job = only_pending_job(&config);
        assert_eq!(job.text, extended_more);
        assert_eq!(
            job_triples(&job),
            vec![
                triple("codex", OTHER_PROJECT, "claimed"),
                triple("codex", TEST_PROJECT, "hook"),
            ]
        );
    }

    #[test]
    fn pending_extension_replaces_whatever_the_project_and_keeps_the_pending_one() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let path = tmp.path().join("memory_queue");
        // Returns the outcome, the project the pending job ends up with and
        // who it names.
        let replace = |pending: Option<&str>, incoming: Option<&str>| {
            let mut job = project_job(MemoryJobMode::Full, pending);
            job.text = "session transcript v1".into();
            job.attempts = 2;
            std::fs::write(&path, serde_json::to_string(&job).unwrap() + "\n").unwrap();
            let outcome = try_replace_pending_extension(
                &path,
                "codex",
                "hook_post",
                "session transcript v1 plus a new turn",
                &MemoryJobMode::Full,
                &None,
                &None,
                IncomingEvent {
                    contributors: &[super::super::persist::hook_provenance("codex", incoming)],
                    hook_captured: true,
                    text: "session transcript v1 plus a new turn",
                },
            )
            .unwrap();
            assert_eq!(outcome, Some(EnqueueOutcome::Replaced));
            let content = std::fs::read_to_string(&path).unwrap();
            assert_eq!(content.lines().count(), 1);
            let job: MemoryJob = serde_json::from_str(content.lines().next().unwrap()).unwrap();
            assert_eq!(job.text, "session transcript v1 plus a new turn");
            assert_eq!(job.project.as_deref(), pending);
            assert_eq!(job.attempts, 0);
            job_triples(&job)
        };
        // The event's entry is `hook`; the entry of the replaced text is
        // `claimed`, unless it names the same agent and project as the
        // event's entry, which then covers it.
        let hook = |project: &str| triple("codex", project, "hook");
        let claimed = |project: &str| triple("codex", project, "claimed");
        assert_eq!(
            replace(Some(TEST_PROJECT), Some(TEST_PROJECT)),
            vec![hook(TEST_PROJECT)]
        );
        assert_eq!(replace(None, None), vec![hook("")]);
        assert_eq!(
            replace(None, Some(TEST_PROJECT)),
            vec![claimed(""), hook(TEST_PROJECT)]
        );
        assert_eq!(
            replace(Some(TEST_PROJECT), None),
            vec![hook(""), claimed(TEST_PROJECT)]
        );
        assert_eq!(
            replace(Some(TEST_PROJECT), Some(OTHER_PROJECT)),
            vec![hook(OTHER_PROJECT), claimed(TEST_PROJECT)]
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
        // On disk a hook job names its contributor and says a hook queued it.
        assert_eq!(
            job.provenance,
            Some(vec![super::super::persist::hook_provenance(
                "codex",
                Some(TEST_PROJECT)
            )])
        );
        assert_eq!(job.hook_captured, Some(true));
        let raw = std::fs::read_to_string(queue_path(&config)).unwrap();
        let value: serde_json::Value = serde_json::from_str(raw.lines().next().unwrap()).unwrap();
        assert_eq!(value["hook_captured"], true);
        assert_eq!(value["provenance"][0]["origin"], "hook");
        let session = job_session(&job).unwrap();
        persist_session_job(&config, &job, &session, docker_result()).unwrap();
        assert_eq!(
            all_contributors(&config),
            vec![triple("codex", TEST_PROJECT, "hook")]
        );
    }

    /// A queue line written by rein 1.5.x has no contributor list. That
    /// build queued hook, ingest and proxy jobs in the same shape, so the
    /// label of such a line is recorded as `claimed`, whatever its source.
    #[test]
    fn memory_job_from_before_the_provenance_field_is_recorded_as_claimed() {
        use crate::store::provenance::{Provenance, ProvenanceOrigin};
        let hook_shaped = r#"{"id":"j0","mode":"Quick","source":"hook_post",
            "source_label":"source:main-agent","agent_label":"codex","is_subagent":false,
            "priority":10,"source_query":null,"text":"t","created_at":"2026-12-09T00:00:00Z",
            "project":"github.com/acme/widgets"}"#;
        let job: MemoryJob = serde_json::from_str(hook_shaped).unwrap();
        assert_eq!(job.provenance, None);
        assert_eq!(job.hook_captured, None);
        assert_eq!(
            job_contributors(&job),
            vec![Provenance {
                agent: Some("codex".to_string()),
                project: Some(TEST_PROJECT.to_string()),
                origin: ProvenanceOrigin::Claimed,
            }]
        );
        let (config, _tmp) = isolated_config();
        persist_quick_job(&config, &job, vec![docker_item()]).unwrap();
        assert_eq!(
            all_contributors(&config),
            vec![triple("codex", TEST_PROJECT, "claimed")]
        );

        // An ingest job of that build carrying the label its caller supplied.
        let ingest_shaped = r#"{"id":"j1","mode":"Full","source":"ingest_session",
            "source_label":"explicit-ingest","agent_label":"Claude-Code@run7","is_subagent":false,
            "priority":95,"source_query":null,"text":"t","artifact_id":"a1",
            "created_at":"2026-12-09T00:00:00Z"}"#;
        let job: MemoryJob = serde_json::from_str(ingest_shaped).unwrap();
        assert_eq!(job.hook_captured, None);
        let (config, _tmp) = isolated_config();
        persist_full_job(&config, &job, docker_result()).unwrap();
        assert_eq!(
            all_contributors(&config),
            vec![triple("claude-code", "", "claimed")]
        );
    }

    #[test]
    fn an_old_ingest_job_never_records_the_fallback_label() {
        let (config, _tmp) = isolated_config();
        let mut job = old_format_job(MemoryJobMode::Full, None);
        job.agent_label = MANUAL_INGEST_LABEL.to_string();
        assert!(job_contributors(&job).iter().all(|who| who.is_empty()));
        persist_full_job(&config, &job, docker_result()).unwrap();
        assert_eq!(all_contributors(&config), Vec::new());

        // With a project on the line, the project alone is recorded.
        let (config, _tmp) = isolated_config();
        let mut job = old_format_job(MemoryJobMode::Full, Some(TEST_PROJECT));
        job.agent_label = MANUAL_INGEST_LABEL.to_string();
        persist_full_job(&config, &job, docker_result()).unwrap();
        assert_eq!(
            all_contributors(&config),
            vec![triple("", TEST_PROJECT, "claimed")]
        );
    }

    /// `line` holds a job with `PENDING_TEXT` queued under the label `codex`
    /// from `hook_post`. It must parse, record `recorded`, cover a similar
    /// event and be replaced by a longer snapshot of its text.
    fn assert_odd_line_is_still_a_job(
        name: &str,
        line: &str,
        recorded: &[(String, String, String)],
    ) {
        let job: MemoryJob = serde_json::from_str(line).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(job.text, PENDING_TEXT, "{name}");

        // It records what can be read.
        let (config, _tmp) = isolated_config();
        persist_quick_job(&config, &job, vec![docker_item()]).unwrap();
        assert_eq!(all_contributors(&config), recorded, "{name}");

        // It still covers a similar event, whose sender joins it.
        let (config, _tmp) = isolated_config();
        let path = queue_path(&config);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, format!("{line}\n")).unwrap();
        assert_eq!(
            enqueue_event(&config, "claude-code", Some(OTHER_PROJECT), SIMILAR_TEXT),
            EnqueueOutcome::CoveredByPending,
            "{name}"
        );
        let covered = only_pending_job(&config);
        assert_eq!(covered.text, PENDING_TEXT, "{name}");
        let mut expected = recorded.to_vec();
        expected.push(triple("claude-code", OTHER_PROJECT, "claimed"));
        expected.sort();
        assert_eq!(job_triples(&covered), expected, "{name}");

        // It is still replaced by a longer snapshot of its text.
        std::fs::write(&path, format!("{line}\n")).unwrap();
        let longer = format!("{PENDING_TEXT} And one more turn.");
        let outcome = try_replace_pending_extension(
            &path,
            "codex",
            "hook_post",
            &longer,
            &MemoryJobMode::Quick,
            &None,
            &None,
            IncomingEvent {
                contributors: &[super::super::persist::hook_provenance(
                    "codex",
                    Some(OTHER_PROJECT),
                )],
                hook_captured: true,
                text: &longer,
            },
        )
        .unwrap();
        assert_eq!(outcome, Some(EnqueueOutcome::Replaced), "{name}");
        let replaced = only_pending_job(&config);
        assert_eq!(replaced.text, longer, "{name}");
        let mut expected: Vec<_> = recorded
            .iter()
            .map(|(agent, project, origin)| {
                let origin = if origin == "hook" { "claimed" } else { origin };
                triple(agent, project, origin)
            })
            .collect();
        expected.push(triple("codex", OTHER_PROJECT, "hook"));
        expected.sort();
        assert_eq!(job_triples(&replaced), expected, "{name}");
    }

    /// A value of the wrong type in `provenance` or `hook_captured` must not
    /// make the line unreadable: the job would never be extracted and would
    /// no longer cover or absorb later events.
    #[test]
    fn a_line_with_an_odd_provenance_or_capture_flag_is_still_a_job() {
        use serde_json::json;
        let codex_claimed = vec![triple("codex", TEST_PROJECT, "claimed")];
        let hook_entry = json!([{"agent": "codex", "project": TEST_PROJECT, "origin": "hook"}]);
        let cases: Vec<(&str, serde_json::Value, serde_json::Value, Vec<_>)> = vec![
            // A `provenance` that is not a list reads as absent: the line's
            // label and project, as `claimed`.
            ("null list", json!(null), json!(true), codex_claimed.clone()),
            ("number list", json!(5), json!(true), codex_claimed.clone()),
            (
                "object list",
                json!({"agent": "x"}),
                json!(true),
                codex_claimed.clone(),
            ),
            (
                "string list",
                json!("hook"),
                json!(false),
                codex_claimed.clone(),
            ),
            // A flag that is not a boolean reads as absent, so the list is
            // the list of an earlier build.
            (
                "null flag",
                hook_entry.clone(),
                json!(null),
                codex_claimed.clone(),
            ),
            (
                "number flag",
                hook_entry.clone(),
                json!(1),
                codex_claimed.clone(),
            ),
            (
                "string flag",
                hook_entry.clone(),
                json!("true"),
                codex_claimed.clone(),
            ),
            (
                "object flag",
                hook_entry.clone(),
                json!({}),
                codex_claimed.clone(),
            ),
            // An origin that is not a string is `claimed`.
            (
                "number origin",
                json!([{"agent": "codex", "project": TEST_PROJECT, "origin": 7}]),
                json!(true),
                codex_claimed.clone(),
            ),
            (
                "null origin",
                json!([{"agent": "codex", "project": TEST_PROJECT, "origin": null}]),
                json!(true),
                codex_claimed.clone(),
            ),
            // An entry that is not readable is dropped; the others stay.
            (
                "odd entries",
                json!([5, null, {"agent": 5, "origin": "hook"},
                       {"agent": "gemini", "project": null, "origin": "hook"}]),
                json!(true),
                vec![triple("gemini", "", "hook")],
            ),
            (
                "only odd entries",
                json!(["x", {"project": []}]),
                json!(true),
                vec![],
            ),
            // An entry is a JSON object; the same fields as a list are not
            // an entry.
            (
                "array entry",
                json!([["codex", TEST_PROJECT, "hook"]]),
                json!(true),
                vec![],
            ),
        ];
        for (name, list, flag, recorded) in cases {
            let mut value =
                serde_json::to_value(project_job(MemoryJobMode::Quick, Some(TEST_PROJECT)))
                    .unwrap();
            value["text"] = json!(PENDING_TEXT);
            value["provenance"] = list;
            value["hook_captured"] = flag;
            assert_odd_line_is_still_a_job(name, &value.to_string(), &recorded);
        }

        // A `project` that is not a string reads as no project.
        let mut value = serde_json::to_value(old_format_job(MemoryJobMode::Quick, None)).unwrap();
        for odd in [json!(7), json!({"id": "x"}), json!(["a"]), json!(false)] {
            value["project"] = odd.clone();
            let job: MemoryJob = serde_json::from_str(&value.to_string())
                .unwrap_or_else(|e| panic!("project {odd}: {e}"));
            assert_eq!(job.project, None, "project {odd}");
            assert_eq!(job_triples(&job), vec![triple("codex", "", "claimed")]);
        }

        // The fallback label of an ingest names nobody, also on such a line.
        let mut value = serde_json::to_value(project_job(MemoryJobMode::Quick, None)).unwrap();
        value["agent_label"] = json!(MANUAL_INGEST_LABEL);
        value["provenance"] = json!(17);
        let job: MemoryJob = serde_json::from_str(&value.to_string()).unwrap();
        let (config, _tmp) = isolated_config();
        persist_quick_job(&config, &job, vec![docker_item()]).unwrap();
        assert_eq!(all_contributors(&config), Vec::new());
    }

    /// The rewrite replaces the queue file through a temporary file that is
    /// gone afterwards.
    #[test]
    fn the_queue_rewrite_replaces_the_file_and_leaves_no_temporary_file() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let path = tmp.path().join("memory_queue");
        std::fs::write(&path, "old\n").unwrap();
        let lines = vec!["new-1".to_string(), "new-2".to_string()];
        rewrite_queue_lines(&path, &lines).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "new-1\nnew-2\n");
        assert!(!path.with_extension("tmp-replace").exists());
    }

    /// When the rewrite itself cannot be done, the extension replace
    /// reports the error, as it did before contributors existed, and the
    /// queue is intact.
    #[test]
    fn a_failed_rewrite_fails_the_extension_replace() {
        let (config, _tmp) = isolated_config();
        let (base, extended) = growing_text();
        assert_eq!(
            enqueue_full_hook_event(&config, "codex", Some(TEST_PROJECT), &base),
            EnqueueOutcome::Enqueued
        );
        let before = std::fs::read_to_string(queue_path(&config)).unwrap();
        std::fs::create_dir(queue_path(&config).with_extension("tmp-replace")).unwrap();
        let result = queue_memory_job(
            &config,
            MemoryJobMode::Full,
            "hook_stop",
            "source:main-agent",
            "codex".to_string(),
            false,
            95,
            None,
            extended,
            Some(TEST_PROJECT.to_string()),
        );
        assert!(result.is_err());
        assert_eq!(
            std::fs::read_to_string(queue_path(&config)).unwrap(),
            before
        );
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

    #[test]
    fn identical_event_from_another_project_is_suppressed_and_credited() {
        for (first, second) in [
            (Some(TEST_PROJECT), Some(OTHER_PROJECT)),
            (Some(TEST_PROJECT), None),
            (None, Some(OTHER_PROJECT)),
        ] {
            let (config, _tmp) = isolated_config();
            assert_eq!(
                enqueue_event(&config, "codex", first, PENDING_TEXT),
                EnqueueOutcome::Enqueued
            );
            // Byte-identical text: the full-fingerprint path.
            assert_eq!(
                enqueue_event(&config, "codex", second, PENDING_TEXT),
                EnqueueOutcome::SuppressedDuplicate
            );
            let job = only_pending_job(&config);
            assert_eq!(job.project.as_deref(), first);
            assert_eq!(
                job_triples(&job),
                sorted(vec![
                    triple("codex", first.unwrap_or(""), "hook"),
                    triple("codex", second.unwrap_or(""), "hook"),
                ])
            );
        }
    }

    #[test]
    fn identical_event_from_another_agent_is_suppressed_and_credited() {
        let (config, _tmp) = isolated_config();
        assert_eq!(
            enqueue_event(&config, "codex", Some(TEST_PROJECT), PENDING_TEXT),
            EnqueueOutcome::Enqueued
        );
        assert_eq!(
            enqueue_event(&config, "claude-code", Some(TEST_PROJECT), PENDING_TEXT),
            EnqueueOutcome::SuppressedDuplicate
        );
        let job = only_pending_job(&config);
        assert_eq!(job.agent_label, "codex");
        assert_eq!(
            job_triples(&job),
            vec![
                triple("claude-code", TEST_PROJECT, "hook"),
                triple("codex", TEST_PROJECT, "hook"),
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

    /// The preview-similarity path of the recent-events check (same exact
    /// label, near-identical text) drops the event whatever its project.
    /// The pending job's text is neither the event's text nor a byte
    /// extension of it, so nothing says the job stands in for the event and
    /// its contributor is not added.
    #[test]
    fn similar_event_from_the_same_agent_in_another_project_is_suppressed_without_credit() {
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
            EnqueueOutcome::SuppressedDuplicate
        );
        let job = only_pending_job(&config);
        assert_eq!(job.text, SIMILAR_TEXT);
        assert_eq!(job.project.as_deref(), Some(TEST_PROJECT));
        assert_eq!(
            job_triples(&job),
            vec![triple("codex", TEST_PROJECT, "hook")]
        );
    }

    /// A suppressed event must not be credited to a pending job of another
    /// agent just because the two texts look alike.
    #[test]
    fn suppressed_event_is_not_credited_to_a_similar_job_of_another_agent() {
        const THIRD_TEXT: &str = "The staging deploy job needs the VPN to be up before the runner \
             starts, and the runner must hold the deploy lock for the whole rollout window again.";
        assert!(crate::extract::similarity(PENDING_TEXT, THIRD_TEXT) > 0.94);
        let (config, _tmp) = isolated_config();
        assert_eq!(
            enqueue_event(&config, "codex", Some(TEST_PROJECT), SIMILAR_TEXT),
            EnqueueOutcome::Enqueued
        );
        // codex's job has been drained; another agent's similar job is
        // what the queue holds now.
        let mut other = project_job(MemoryJobMode::Quick, Some(OTHER_PROJECT));
        relabel(&mut other, "claude-code");
        other.text = THIRD_TEXT.to_string();
        let line = serde_json::to_string(&other).unwrap() + "\n";
        std::fs::write(queue_path(&config), &line).unwrap();
        assert_eq!(
            enqueue_event(&config, "codex", Some(TEST_PROJECT), PENDING_TEXT),
            EnqueueOutcome::SuppressedDuplicate
        );
        assert_eq!(
            std::fs::read_to_string(queue_path(&config)).unwrap(),
            line,
            "the other agent's job is untouched"
        );
    }

    /// A suppressed event is credited to a pending job whose text is a
    /// byte extension of the event's text, or which the event's text
    /// byte-extends. The job keeps its own text, which is not the event's,
    /// so the credit is `claimed`.
    #[test]
    fn suppressed_event_is_credited_to_a_job_its_text_is_a_byte_prefix_of_or_extends() {
        // The trailing punctuation disappears in the normalized text, so
        // the recent-events check sees a duplicate, not an extension.
        let longer = format!("{PENDING_TEXT}!!!");
        for (first, second) in [
            (longer.as_str(), PENDING_TEXT),
            (PENDING_TEXT, longer.as_str()),
        ] {
            let (config, _tmp) = isolated_config();
            assert_eq!(
                enqueue_event(&config, "codex", Some(TEST_PROJECT), first),
                EnqueueOutcome::Enqueued
            );
            assert_eq!(
                enqueue_event(&config, "codex", Some(OTHER_PROJECT), second),
                EnqueueOutcome::SuppressedDuplicate
            );
            let job = only_pending_job(&config);
            assert_eq!(job.text, first);
            assert_eq!(
                job_triples(&job),
                vec![
                    triple("codex", OTHER_PROJECT, "claimed"),
                    triple("codex", TEST_PROJECT, "hook"),
                ]
            );
        }
    }

    /// Crediting is bookkeeping on top of a decision that is already made.
    /// When the queue file cannot be rewritten the event is dropped exactly
    /// as it was before contributors were merged, and the queue is intact.
    #[test]
    fn a_failed_contributor_rewrite_does_not_change_the_outcome() {
        let hook_event = |config: &ReinConfig, agent: &str, text: &str| {
            queue_memory_job(
                config,
                MemoryJobMode::Quick,
                "hook_post",
                "source:main-agent",
                agent.to_string(),
                false,
                10,
                None,
                text.to_string(),
                Some(TEST_PROJECT.to_string()),
            )
        };
        let (config, _tmp) = isolated_config();
        assert_eq!(
            hook_event(&config, "codex", PENDING_TEXT).unwrap(),
            EnqueueOutcome::Enqueued
        );
        let before = std::fs::read_to_string(queue_path(&config)).unwrap();
        // A directory where the rewrite puts its temporary file makes every
        // rewrite fail without touching permissions.
        std::fs::create_dir(queue_path(&config).with_extension("tmp-replace")).unwrap();

        // Suppressed as a duplicate of the pending job.
        assert_eq!(
            hook_event(&config, "claude-code", PENDING_TEXT).unwrap(),
            EnqueueOutcome::SuppressedDuplicate
        );
        // Covered by the pending job.
        assert_eq!(
            hook_event(&config, "gemini", SIMILAR_TEXT).unwrap(),
            EnqueueOutcome::CoveredByPending
        );
        assert_eq!(
            std::fs::read_to_string(queue_path(&config)).unwrap(),
            before
        );
    }

    /// A line of the queue file that does not parse is skipped by the
    /// crediting step and kept as it is.
    #[test]
    fn crediting_skips_an_unparseable_queue_line_and_keeps_it() {
        let (config, _tmp) = isolated_config();
        assert_eq!(
            enqueue_event(&config, "codex", Some(TEST_PROJECT), PENDING_TEXT),
            EnqueueOutcome::Enqueued
        );
        let path = queue_path(&config);
        let good = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, format!("{{not json\n{good}{{\"id\":7}}\n")).unwrap();
        assert_eq!(
            enqueue_event(&config, "claude-code", Some(TEST_PROJECT), PENDING_TEXT),
            EnqueueOutcome::SuppressedDuplicate
        );
        let after = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = after.lines().collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0], "{not json");
        assert_eq!(lines[2], "{\"id\":7}");
        let job: MemoryJob = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(
            job_triples(&job),
            vec![
                triple("claude-code", TEST_PROJECT, "hook"),
                triple("codex", TEST_PROJECT, "hook"),
            ]
        );
    }

    /// Lists hold the collapsed label, whoever supplied the entry.
    #[test]
    fn contributor_lists_store_the_collapsed_agent_label() {
        use crate::store::provenance::ProvenanceOrigin;
        let agents = |job: &MemoryJob| -> Vec<Option<String>> {
            job.provenance
                .as_ref()
                .unwrap()
                .iter()
                .map(|who| who.agent.clone())
                .collect()
        };
        let (config, _tmp) = isolated_config();
        enqueue_event(
            &config,
            "Claude-Code:Explore@a5521bf0",
            Some(TEST_PROJECT),
            PENDING_TEXT,
        );
        assert_eq!(
            agents(&only_pending_job(&config)),
            vec![Some("claude-code:explore".to_string())]
        );
        // A merged contributor is collapsed too.
        enqueue_event(&config, " Codex@run9 ", Some(TEST_PROJECT), PENDING_TEXT);
        let job = only_pending_job(&config);
        assert_eq!(
            agents(&job),
            vec![
                Some("claude-code:explore".to_string()),
                Some("codex".to_string())
            ]
        );
        // The job's own label is still the one the hook reported.
        assert_eq!(job.agent_label, "Claude-Code:Explore@a5521bf0");

        // A line an older build wrote gets its label collapsed when a
        // contributor is merged into it.
        let (config, _tmp) = isolated_config();
        let mut old = old_format_job(MemoryJobMode::Quick, Some(TEST_PROJECT));
        old.agent_label = "Codex:Worker@run1".to_string();
        old.text = PENDING_TEXT.to_string();
        let path = queue_path(&config);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, serde_json::to_string(&old).unwrap() + "\n").unwrap();
        assert_eq!(
            enqueue_event(&config, "gemini", Some(TEST_PROJECT), SIMILAR_TEXT),
            EnqueueOutcome::CoveredByPending
        );
        let job = only_pending_job(&config);
        assert_eq!(
            agents(&job),
            vec![Some("codex:worker".to_string()), Some("gemini".to_string())]
        );
        assert_eq!(
            job_triples(&job),
            vec![
                triple("codex:worker", TEST_PROJECT, "claimed"),
                triple("gemini", TEST_PROJECT, "claimed"),
            ]
        );

        let (config, _tmp) = isolated_config();
        enqueue_attributed(
            &config,
            MANUAL_INGEST_LABEL,
            PENDING_TEXT,
            vec![
                who("Grok-Build@run3", None, ProvenanceOrigin::Claimed),
                who("grok-build", None, ProvenanceOrigin::Claimed),
                who(
                    "unknown-agent",
                    Some(TEST_PROJECT),
                    ProvenanceOrigin::Client,
                ),
            ],
        );
        assert_eq!(
            agents(&only_pending_job(&config)),
            vec![Some("grok-build".to_string()), None]
        );
    }

    /// A job lists at most 32 contributors. Once the list is full of
    /// trusted entries, a further one is dropped, trusted or not.
    #[test]
    fn a_contributor_list_is_capped() {
        use crate::store::provenance::ProvenanceOrigin;
        let (config, _tmp) = isolated_config();
        assert_eq!(
            enqueue_event(&config, "agent-0", Some(TEST_PROJECT), PENDING_TEXT),
            EnqueueOutcome::Enqueued
        );
        for n in 1..40 {
            assert_eq!(
                enqueue_event(
                    &config,
                    &format!("agent-{n}"),
                    Some(TEST_PROJECT),
                    PENDING_TEXT
                ),
                EnqueueOutcome::SuppressedDuplicate
            );
        }
        let list = only_pending_job(&config).provenance.unwrap();
        assert_eq!(list.len(), MAX_JOB_CONTRIBUTORS);
        assert_eq!(MAX_JOB_CONTRIBUTORS, 32);
        let expected: Vec<Option<String>> = (0..32).map(|n| Some(format!("agent-{n}"))).collect();
        assert_eq!(
            list.iter().map(|who| who.agent.clone()).collect::<Vec<_>>(),
            expected
        );
        assert!(list.iter().all(|who| who.origin == ProvenanceOrigin::Hook));
        // A local contributor with the same bytes finds no `claimed` entry
        // to displace.
        assert_eq!(
            queue_memory_job_attributed(
                &config,
                MemoryJobMode::Quick,
                "ingest_session",
                "mcp",
                MANUAL_INGEST_LABEL.to_string(),
                false,
                10,
                None,
                PENDING_TEXT.to_string(),
                None,
                None,
                vec![who("rein-cli", None, ProvenanceOrigin::Local)],
            )
            .unwrap(),
            EnqueueOutcome::SuppressedDuplicate
        );
        assert_eq!(only_pending_job(&config).provenance.unwrap(), list);

        // The list a caller hands in is capped the same way.
        let (config, _tmp) = isolated_config();
        enqueue_attributed(
            &config,
            MANUAL_INGEST_LABEL,
            PENDING_TEXT,
            (0..40)
                .map(|n| who(&format!("client-{n}"), None, ProvenanceOrigin::Claimed))
                .collect(),
        );
        let list = only_pending_job(&config).provenance.unwrap();
        assert_eq!(list.len(), 32);
        assert_eq!(list[31].agent.as_deref(), Some("client-31"));
    }

    /// One entry with an origin this build does not know must not make the
    /// whole line unparseable: the drain would drop the job silently.
    #[test]
    fn a_job_with_an_unknown_origin_still_parses_and_records_claimed() {
        let mut value =
            serde_json::to_value(project_job(MemoryJobMode::Quick, Some(TEST_PROJECT))).unwrap();
        value["provenance"][0]["origin"] = serde_json::json!("verified-remote");
        let job: MemoryJob = serde_json::from_str(&value.to_string()).unwrap();
        let (config, _tmp) = isolated_config();
        persist_quick_job(&config, &job, vec![docker_item()]).unwrap();
        assert_eq!(
            all_contributors(&config),
            vec![triple("codex", TEST_PROJECT, "claimed")]
        );
    }

    /// Identical text submitted by two callers is one job that names both.
    #[test]
    fn identical_ingest_from_another_caller_is_suppressed_and_credited() {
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
        for _ in 0..2 {
            assert_eq!(
                enqueue(client("cursor")),
                EnqueueOutcome::SuppressedDuplicate
            );
        }
        // A job queued under the fallback label by an older build names
        // nobody, so it adds nobody.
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
            EnqueueOutcome::SuppressedDuplicate
        );
        let job = only_pending_job(&config);
        assert_eq!(job.provenance.as_ref().map(Vec::len), Some(2));
        assert_eq!(
            job_triples(&job),
            vec![
                triple("claude-desktop", "", "client"),
                triple("cursor", "", "client"),
            ]
        );
    }

    #[test]
    fn recent_event_entry_from_an_earlier_build_still_deserializes() {
        // Cache lines as written by 1.5.x, and by builds of this branch that
        // also stored the project and the contributor list.
        let old = r#"{"items":[{"fingerprint":"f","full_fingerprint":"g","is_full":false,
            "tail_fingerprint":"t","normalized_len":3,"preview":"p","agent_label":"codex",
            "created_at":"2026-12-09T00:00:00Z"},
            {"fingerprint":"f","full_fingerprint":"g","is_full":false,
            "tail_fingerprint":"t","normalized_len":3,"preview":"p","agent_label":"codex",
            "project":"github.com/acme/widgets","provenance":[],
            "created_at":"2026-12-09T00:00:00Z"}]}"#;
        let state: RecentEventState = serde_json::from_str(old).unwrap();
        assert_eq!(state.items.len(), 2);
        assert_eq!(state.items[1].agent_label, "codex");
    }

    /// The pending-queue check never looked at the agent label: similar
    /// text is covered whoever sent it, and the sender is added to the job.
    #[test]
    fn pending_job_covers_similar_text_whatever_the_agent_label() {
        let (outcome, jobs) = enqueue_similar_to_pending(
            ("claude-code:Explore@a5521bf0", Some(TEST_PROJECT)),
            ("claude-code:Explore@0c9d3e11", Some(TEST_PROJECT)),
        );
        assert_eq!(outcome, EnqueueOutcome::CoveredByPending);
        assert_eq!(jobs.len(), 1);
        // Another run of the same subagent type is the same contributor,
        // already listed as `hook`.
        assert_eq!(
            job_triples(&jobs[0]),
            vec![triple("claude-code:explore", TEST_PROJECT, "hook")]
        );
        let (outcome, jobs) = enqueue_similar_to_pending(
            ("claude-code:Explore@a5521bf0", Some(TEST_PROJECT)),
            ("claude-code:Plan@0c9d3e11", Some(TEST_PROJECT)),
        );
        assert_eq!(outcome, EnqueueOutcome::CoveredByPending);
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].agent_label, "claude-code:Explore@a5521bf0");
        assert_eq!(
            job_triples(&jobs[0]),
            vec![
                triple("claude-code:explore", TEST_PROJECT, "hook"),
                triple("claude-code:plan", TEST_PROJECT, "claimed"),
            ]
        );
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

    /// The extension replace compares the agent label exactly, as it did
    /// before v1.6.0: another run of the same subagent type is another
    /// label, so its longer text is queued on its own.
    #[test]
    fn pending_extension_compares_the_exact_agent_label() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let path = tmp.path().join("memory_queue");
        let mut job = project_job(MemoryJobMode::Full, None);
        relabel(&mut job, "claude-code:Explore@a5521bf0");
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
                IncomingEvent {
                    contributors: &[],
                    hook_captured: true,
                    text: "session transcript v1 plus a new turn",
                },
            )
            .unwrap()
        };
        assert_eq!(replace("claude-code:Plan@0c9d3e11"), None);
        assert_eq!(replace("claude-code:Explore@0c9d3e11"), None);
        assert_eq!(replace("claude-code:explore@a5521bf0"), None);
        assert_eq!(
            replace("claude-code:Explore@a5521bf0"),
            Some(EnqueueOutcome::Replaced)
        );
    }

    // ---- a trusted origin never rides on text another source supplied ----

    fn who(
        agent: &str,
        project: Option<&str>,
        origin: crate::store::provenance::ProvenanceOrigin,
    ) -> crate::store::provenance::Provenance {
        crate::store::provenance::Provenance {
            agent: Some(agent.to_string()),
            project: project.map(str::to_string),
            origin,
        }
    }

    /// Queue `text` the way the ingest op does for a caller the server
    /// established as `entries`.
    fn enqueue_attributed(
        config: &ReinConfig,
        label: &str,
        text: &str,
        entries: Vec<crate::store::provenance::Provenance>,
    ) -> EnqueueOutcome {
        queue_memory_job_attributed(
            config,
            MemoryJobMode::Full,
            "ingest_session",
            "mcp",
            label.to_string(),
            false,
            95,
            None,
            text.to_string(),
            None,
            None,
            entries,
        )
        .unwrap()
    }

    /// One Full hook enqueue (the Stop hook shape).
    fn enqueue_full_hook_event(
        config: &ReinConfig,
        agent: &str,
        project: Option<&str>,
        text: &str,
    ) -> EnqueueOutcome {
        queue_memory_job(
            config,
            MemoryJobMode::Full,
            "hook_stop",
            "source:main-agent",
            agent.to_string(),
            false,
            95,
            None,
            text.to_string(),
            project.map(str::to_string),
        )
        .unwrap()
    }

    fn has_trusted_row(rows: &[(String, String, String)]) -> bool {
        rows.iter()
            .any(|(_, _, origin)| origin == "hook" || origin == "local")
    }

    #[test]
    fn every_queued_job_names_its_contributors_and_says_whether_a_hook_queued_it() {
        use crate::store::provenance::ProvenanceOrigin;
        let (config, _tmp) = isolated_config();
        enqueue_event(&config, "Codex@run1", Some(TEST_PROJECT), PENDING_TEXT);
        let job = only_pending_job(&config);
        assert_eq!(job.hook_captured, Some(true));
        assert_eq!(job.provenance.as_ref().map(Vec::len), Some(1));
        assert_eq!(
            job_triples(&job),
            vec![triple("codex", TEST_PROJECT, "hook")]
        );

        let (config, _tmp) = isolated_config();
        enqueue_attributed(
            &config,
            "codex",
            PENDING_TEXT,
            vec![who("rein-cli", Some(TEST_PROJECT), ProvenanceOrigin::Local)],
        );
        let job = only_pending_job(&config);
        assert_eq!(job.hook_captured, Some(false));
        assert_eq!(
            job_triples(&job),
            vec![triple("rein-cli", TEST_PROJECT, "local")]
        );

        let (config, _tmp) = isolated_config();
        crate::proxy::extract::queue_proxy_response(&config, None, PENDING_TEXT.to_string())
            .unwrap();
        let job = only_pending_job(&config);
        assert_eq!(job.hook_captured, Some(false));
        assert_eq!(job.provenance, Some(vec![]));
    }

    /// The text of the pending job came from a remote caller. A hook event
    /// that merely resembles it is dropped, so what gets extracted is the
    /// remote text: the hook contributor may be named, but not as `hook`.
    #[test]
    fn hook_event_covered_by_a_pending_remote_ingest_is_only_claimed() {
        use crate::store::provenance::ProvenanceOrigin;
        let (config, _tmp) = isolated_config();
        assert_eq!(
            enqueue_attributed(
                &config,
                MANUAL_INGEST_LABEL,
                PENDING_TEXT,
                vec![who("claude-desktop", None, ProvenanceOrigin::Client)],
            ),
            EnqueueOutcome::Enqueued
        );
        assert_eq!(
            enqueue_event(&config, "codex", Some(TEST_PROJECT), SIMILAR_TEXT),
            EnqueueOutcome::CoveredByPending
        );
        let job = only_pending_job(&config);
        assert_eq!(job.text, PENDING_TEXT);
        assert_eq!(job.hook_captured, Some(false));
        let expected = vec![
            triple("claude-desktop", "", "client"),
            triple("codex", TEST_PROJECT, "claimed"),
        ];
        assert_eq!(job_triples(&job), expected);
        persist_full_job(&config, &job, docker_result()).unwrap();
        let rows = all_contributors(&config);
        assert_eq!(rows, expected);
        assert!(!has_trusted_row(&rows));
    }

    /// A local ingest that a pending hook job covers did not supply the text
    /// that is extracted either.
    #[test]
    fn local_ingest_covered_by_a_pending_hook_job_is_only_claimed() {
        use crate::store::provenance::ProvenanceOrigin;
        let (config, _tmp) = isolated_config();
        assert_eq!(
            enqueue_full_hook_event(&config, "codex", Some(TEST_PROJECT), PENDING_TEXT),
            EnqueueOutcome::Enqueued
        );
        assert_eq!(
            enqueue_attributed(
                &config,
                MANUAL_INGEST_LABEL,
                SIMILAR_TEXT,
                vec![who(
                    "rein-cli",
                    Some(OTHER_PROJECT),
                    ProvenanceOrigin::Local
                )],
            ),
            EnqueueOutcome::CoveredByPending
        );
        let job = only_pending_job(&config);
        assert_eq!(job.hook_captured, Some(true));
        assert_eq!(
            job_triples(&job),
            vec![
                triple("codex", TEST_PROJECT, "hook"),
                triple("rein-cli", OTHER_PROJECT, "claimed"),
            ]
        );
    }

    /// Byte-identical text is the text each of them captured or supplied, so
    /// every entry keeps its origin, whichever of the two is pending.
    #[test]
    fn byte_identical_text_keeps_every_origin() {
        use crate::store::provenance::ProvenanceOrigin;
        let ingest = || {
            vec![
                who("rein-cli", Some(OTHER_PROJECT), ProvenanceOrigin::Local),
                who("grok-build", None, ProvenanceOrigin::Claimed),
            ]
        };
        let expected = vec![
            triple("codex", TEST_PROJECT, "hook"),
            triple("grok-build", "", "claimed"),
            triple("rein-cli", OTHER_PROJECT, "local"),
        ];
        // Hook job pending, identical ingest second.
        let (config, _tmp) = isolated_config();
        assert_eq!(
            enqueue_full_hook_event(&config, "codex", Some(TEST_PROJECT), PENDING_TEXT),
            EnqueueOutcome::Enqueued
        );
        assert_eq!(
            enqueue_attributed(&config, MANUAL_INGEST_LABEL, PENDING_TEXT, ingest()),
            EnqueueOutcome::SuppressedDuplicate
        );
        let job = only_pending_job(&config);
        assert_eq!(job.hook_captured, Some(true));
        assert_eq!(job_triples(&job), expected);

        // Ingest job pending, identical hook event second.
        let (config, _tmp) = isolated_config();
        assert_eq!(
            enqueue_attributed(&config, MANUAL_INGEST_LABEL, PENDING_TEXT, ingest()),
            EnqueueOutcome::Enqueued
        );
        assert_eq!(
            enqueue_event(&config, "codex", Some(TEST_PROJECT), PENDING_TEXT),
            EnqueueOutcome::SuppressedDuplicate
        );
        let job = only_pending_job(&config);
        assert_eq!(job.hook_captured, Some(false));
        assert_eq!(job_triples(&job), expected);
    }

    fn growing_session() -> (crate::types::SessionIngest, crate::types::SessionIngest) {
        let base =
            "User: we decided to use postgres for billing because sqlite locks.\n".repeat(40);
        let extended = format!("{base}Assistant: noted, migration plan saved.");
        (session_with_turn(&base), session_with_turn(&extended))
    }

    /// A remote ingest whose text extends a pending hook job replaces that
    /// job's text. What is extracted is then the caller's text, so the hook
    /// entry the job carried is no longer a `hook` entry.
    #[test]
    fn remote_extension_of_a_pending_hook_job_downgrades_its_hook_entry() {
        use crate::store::provenance::ProvenanceOrigin;
        let (config, _tmp) = isolated_config();
        let (first, longer) = growing_session();
        crate::ops::enqueue_ingest_session(
            &config,
            &first,
            Some("codex"),
            false,
            crate::ops::IngestSource::Hook {
                project: Some(TEST_PROJECT.to_string()),
            },
        )
        .unwrap();
        let pending = only_pending_job(&config);
        assert_eq!(pending.hook_captured, Some(true));
        crate::ops::enqueue_ingest_session(
            &config,
            &longer,
            Some("codex"),
            false,
            crate::ops::IngestSource::Caller(who("claude-desktop", None, ProvenanceOrigin::Client)),
        )
        .unwrap();
        let job = only_pending_job(&config);
        assert_eq!(job.id, pending.id, "the pending job was replaced in place");
        assert!(job.text.len() > pending.text.len() && job.text.starts_with(&pending.text));
        assert_eq!(job.hook_captured, Some(false));
        let expected = vec![
            triple("claude-desktop", "", "client"),
            triple("codex", "", "claimed"),
            triple("codex", TEST_PROJECT, "claimed"),
        ];
        assert_eq!(job_triples(&job), expected);
        let session = job_session(&job).unwrap();
        persist_session_job(&config, &job, &session, docker_result()).unwrap();
        let rows = all_contributors(&config);
        assert_eq!(rows, expected);
        assert!(!has_trusted_row(&rows));
    }

    /// The other way round the job's text becomes the text the hook
    /// captured: the hook contributor is `hook`, the job counts as
    /// hook-captured, and the remote job's entries stay what they were.
    #[test]
    fn hook_extension_of_a_pending_remote_job_is_recorded_as_hook() {
        use crate::store::provenance::ProvenanceOrigin;
        let (config, _tmp) = isolated_config();
        let (first, longer) = growing_session();
        crate::ops::enqueue_ingest_session(
            &config,
            &first,
            Some("codex"),
            false,
            crate::ops::IngestSource::Caller(who("claude-desktop", None, ProvenanceOrigin::Client)),
        )
        .unwrap();
        let pending = only_pending_job(&config);
        crate::ops::enqueue_ingest_session(
            &config,
            &longer,
            Some("codex"),
            false,
            crate::ops::IngestSource::Hook {
                project: Some(TEST_PROJECT.to_string()),
            },
        )
        .unwrap();
        let job = only_pending_job(&config);
        assert_eq!(job.id, pending.id);
        assert!(job.text.len() > pending.text.len());
        assert_eq!(job.hook_captured, Some(true));
        let expected = vec![
            triple("claude-desktop", "", "client"),
            triple("codex", "", "claimed"),
            triple("codex", TEST_PROJECT, "hook"),
        ];
        assert_eq!(job_triples(&job), expected);
        let session = job_session(&job).unwrap();
        persist_session_job(&config, &job, &session, docker_result()).unwrap();
        assert_eq!(single_memory_rows(&config), expected);
    }

    fn growing_text() -> (String, String) {
        let base =
            "User: we decided to use postgres for billing because sqlite locks.\n".repeat(40);
        let extended = format!("{base}Assistant: noted, migration plan saved.\n");
        (base, extended)
    }

    /// A local ingest with the job's exact bytes is recorded as `local`
    /// while that text is what the job holds. Once a hook event's longer
    /// text replaces it, the local contributor did not supply the surviving
    /// text. The hook firing that captured the shorter text is the same
    /// agent and project as the new firing, whose `hook` entry covers it.
    #[test]
    fn extension_downgrades_every_trusted_entry_of_the_replaced_text() {
        use crate::store::provenance::ProvenanceOrigin;
        let (config, _tmp) = isolated_config();
        let (base, extended) = growing_text();
        assert_eq!(
            enqueue_full_hook_event(&config, "codex", Some(TEST_PROJECT), &base),
            EnqueueOutcome::Enqueued
        );
        assert_eq!(
            enqueue_attributed(
                &config,
                MANUAL_INGEST_LABEL,
                &base,
                vec![who(
                    "rein-cli",
                    Some(OTHER_PROJECT),
                    ProvenanceOrigin::Local
                )],
            ),
            EnqueueOutcome::SuppressedDuplicate
        );
        assert_eq!(
            job_triples(&only_pending_job(&config)),
            vec![
                triple("codex", TEST_PROJECT, "hook"),
                triple("rein-cli", OTHER_PROJECT, "local"),
            ]
        );
        assert_eq!(
            enqueue_full_hook_event(&config, "codex", Some(TEST_PROJECT), &extended),
            EnqueueOutcome::Replaced
        );
        let job = only_pending_job(&config);
        assert_eq!(job.text, extended);
        assert_eq!(job.hook_captured, Some(true));
        let expected = vec![
            triple("codex", TEST_PROJECT, "hook"),
            triple("rein-cli", OTHER_PROJECT, "claimed"),
        ];
        assert_eq!(job_triples(&job), expected);
        persist_full_job(&config, &job, docker_result()).unwrap();
        assert_eq!(single_memory_rows(&config), expected);
    }

    /// `claimed` entries never keep a trusted one out: with the list full,
    /// a contributor whose text is the job's exact text takes the place of
    /// the most recently added `claimed` entry.
    #[test]
    fn a_trusted_contributor_displaces_the_newest_claimed_entry_of_a_full_list() {
        use crate::store::provenance::ProvenanceOrigin;
        let (config, _tmp) = isolated_config();
        assert_eq!(
            enqueue_full_hook_event(&config, "codex", Some(TEST_PROJECT), PENDING_TEXT),
            EnqueueOutcome::Enqueued
        );
        for n in 0..MAX_JOB_CONTRIBUTORS - 1 {
            let text = format!("{PENDING_TEXT} Reported again as case {n}.");
            assert!(crate::extract::similarity(PENDING_TEXT, &text) > 0.85);
            assert_eq!(
                enqueue_attributed(
                    &config,
                    &format!("remote-{n}"),
                    &text,
                    vec![who(&format!("remote-{n}"), None, ProvenanceOrigin::Claimed)],
                ),
                EnqueueOutcome::CoveredByPending
            );
        }
        let full = only_pending_job(&config).provenance.unwrap();
        assert_eq!(full.len(), MAX_JOB_CONTRIBUTORS);
        assert_eq!(full[31].agent.as_deref(), Some("remote-30"));

        assert_eq!(
            enqueue_attributed(
                &config,
                MANUAL_INGEST_LABEL,
                PENDING_TEXT,
                vec![who(
                    "rein-cli",
                    Some(OTHER_PROJECT),
                    ProvenanceOrigin::Local
                )],
            ),
            EnqueueOutcome::SuppressedDuplicate
        );
        let job = only_pending_job(&config);
        let list = job.provenance.clone().unwrap();
        assert_eq!(list.len(), MAX_JOB_CONTRIBUTORS);
        assert_eq!(
            list[31],
            who("rein-cli", Some(OTHER_PROJECT), ProvenanceOrigin::Local)
        );
        assert_eq!(list[0].origin, ProvenanceOrigin::Hook);
        assert_eq!(list[30].agent.as_deref(), Some("remote-29"));
        assert!(!list
            .iter()
            .any(|who| who.agent.as_deref() == Some("remote-30")));
        persist_full_job(&config, &job, docker_result()).unwrap();
        let rows = single_memory_rows(&config);
        assert_eq!(rows.len(), MAX_JOB_CONTRIBUTORS);
        assert!(rows.contains(&triple("rein-cli", OTHER_PROJECT, "local")));

        // Another remote caller with similar text finds the list full and
        // is not recorded: an entry that is not trusted displaces nobody.
        let text = format!("{PENDING_TEXT} Reported again as case late.");
        assert_eq!(
            enqueue_attributed(
                &config,
                "remote-late",
                &text,
                vec![who("remote-late", None, ProvenanceOrigin::Claimed)],
            ),
            EnqueueOutcome::CoveredByPending
        );
        assert_eq!(only_pending_job(&config).provenance.unwrap(), list);
    }

    /// A line with a contributor list but no `hook_captured` key was written
    /// by an earlier development build, which could put `hook` and `local`
    /// entries on text their contributors did not supply. They are recorded
    /// as `claimed`, and merging into such a line keeps it that way.
    #[test]
    fn a_line_with_a_list_and_no_capture_flag_records_its_trusted_entries_as_claimed() {
        use crate::store::provenance::ProvenanceOrigin;
        let legacy_line = |text: &str| {
            let mut job = project_job(MemoryJobMode::Quick, Some(TEST_PROJECT));
            job.text = text.to_string();
            job.provenance = Some(vec![
                who("codex", Some(TEST_PROJECT), ProvenanceOrigin::Hook),
                who("rein-cli", None, ProvenanceOrigin::Local),
                who("claude-desktop", None, ProvenanceOrigin::Client),
                // Equal to the first entry once that one is downgraded.
                who("Codex@run2", Some(TEST_PROJECT), ProvenanceOrigin::Claimed),
            ]);
            let mut value = serde_json::to_value(&job).unwrap();
            value.as_object_mut().unwrap().remove("hook_captured");
            value.to_string()
        };
        let expected = vec![
            triple("claude-desktop", "", "client"),
            triple("codex", TEST_PROJECT, "claimed"),
            triple("rein-cli", "", "claimed"),
        ];
        let job: MemoryJob = serde_json::from_str(&legacy_line("t")).unwrap();
        assert_eq!(job.hook_captured, None);
        assert_eq!(job_contributors(&job).len(), 3, "equal entries are merged");
        assert_eq!(job_triples(&job), expected);
        let (config, _tmp) = isolated_config();
        persist_quick_job(&config, &job, vec![docker_item()]).unwrap();
        assert_eq!(single_memory_rows(&config), expected);

        // An event with the line's exact text joins it with its own origin;
        // the line's entries are written back downgraded and the rewritten
        // line says whether a hook supplied its text.
        let (config, _tmp) = isolated_config();
        let path = queue_path(&config);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, legacy_line(PENDING_TEXT) + "\n").unwrap();
        assert_eq!(
            enqueue_event(&config, "gemini", Some(OTHER_PROJECT), PENDING_TEXT),
            EnqueueOutcome::CoveredByPending
        );
        let job = only_pending_job(&config);
        assert_eq!(job.hook_captured, Some(false));
        let mut expected = expected;
        expected.push(triple("gemini", OTHER_PROJECT, "hook"));
        expected.sort();
        assert_eq!(job.provenance.as_ref().map(Vec::len), Some(4));
        assert_eq!(job_triples(&job), expected);
        persist_quick_job(&config, &job, vec![docker_item()]).unwrap();
        assert_eq!(single_memory_rows(&config), expected);
    }

    /// A rein 1.5.x line (no list, no flag) that takes a contributor is
    /// rewritten with a list and the flag, so the entry of a byte-identical
    /// hook event stays `hook` when the line is read again.
    #[test]
    fn a_1_5_line_that_takes_a_contributor_is_rewritten_with_the_capture_flag() {
        let (config, _tmp) = isolated_config();
        let mut old = old_format_job(MemoryJobMode::Quick, Some(TEST_PROJECT));
        old.text = PENDING_TEXT.to_string();
        let path = queue_path(&config);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut value = serde_json::to_value(&old).unwrap();
        value.as_object_mut().unwrap().remove("provenance");
        value.as_object_mut().unwrap().remove("hook_captured");
        std::fs::write(&path, value.to_string() + "\n").unwrap();
        assert_eq!(
            enqueue_event(&config, "gemini", Some(OTHER_PROJECT), PENDING_TEXT),
            EnqueueOutcome::CoveredByPending
        );
        let raw = std::fs::read_to_string(&path).unwrap();
        let value: serde_json::Value = serde_json::from_str(raw.lines().next().unwrap()).unwrap();
        assert_eq!(value["hook_captured"], false);
        let job = only_pending_job(&config);
        let expected = vec![
            triple("codex", TEST_PROJECT, "claimed"),
            triple("gemini", OTHER_PROJECT, "hook"),
        ];
        assert_eq!(job_triples(&job), expected);
        persist_quick_job(&config, &job, vec![docker_item()]).unwrap();
        assert_eq!(single_memory_rows(&config), expected);
    }

    /// A `claimed` entry says nothing that a `hook` or `local` entry for
    /// the same agent and project does not already say, so it is not listed.
    #[test]
    fn a_claimed_entry_that_a_trusted_one_covers_is_not_listed() {
        use crate::store::provenance::ProvenanceOrigin;
        let hook = |project: &str| who("codex", Some(project), ProvenanceOrigin::Hook);
        let claimed = |project: &str| who("codex", Some(project), ProvenanceOrigin::Claimed);

        // A growing transcript from one agent in one project: one entry.
        let (config, _tmp) = isolated_config();
        let (base, extended) = growing_text();
        enqueue_full_hook_event(&config, "codex", Some(TEST_PROJECT), &base);
        assert_eq!(
            enqueue_full_hook_event(&config, "Codex@run2", Some(TEST_PROJECT), &base),
            EnqueueOutcome::SuppressedDuplicate
        );
        assert_eq!(
            enqueue_full_hook_event(&config, "codex", Some(TEST_PROJECT), &extended),
            EnqueueOutcome::Replaced
        );
        let job = only_pending_job(&config);
        assert_eq!(job.text, extended);
        assert_eq!(job.provenance, Some(vec![hook(TEST_PROJECT)]));
        persist_full_job(&config, &job, docker_result()).unwrap();
        assert_eq!(
            single_memory_rows(&config),
            vec![triple("codex", TEST_PROJECT, "hook")]
        );

        // A similar event from the same agent and project, covered: nothing
        // is added. Two runs of one subagent type, so that the pending-queue
        // check decides.
        let (config, _tmp) = isolated_config();
        enqueue_event(
            &config,
            "codex:worker@run1",
            Some(TEST_PROJECT),
            PENDING_TEXT,
        );
        let before = std::fs::read_to_string(queue_path(&config)).unwrap();
        assert_eq!(
            enqueue_event(
                &config,
                "codex:worker@run2",
                Some(TEST_PROJECT),
                SIMILAR_TEXT
            ),
            EnqueueOutcome::CoveredByPending
        );
        assert_eq!(
            std::fs::read_to_string(queue_path(&config)).unwrap(),
            before
        );
        // The same agent in another project is a second, `claimed` entry.
        assert_eq!(
            enqueue_event(
                &config,
                "codex:worker@run3",
                Some(OTHER_PROJECT),
                &format!("{SIMILAR_TEXT} Again.")
            ),
            EnqueueOutcome::CoveredByPending
        );
        assert_eq!(
            only_pending_job(&config).provenance,
            Some(vec![
                who("codex:worker", Some(TEST_PROJECT), ProvenanceOrigin::Hook),
                who(
                    "codex:worker",
                    Some(OTHER_PROJECT),
                    ProvenanceOrigin::Claimed
                ),
            ])
        );

        // A `claimed` entry that is listed first goes when the trusted one
        // arrives; `client` and `backfill` entries of the same name, and a
        // `claimed` one for another project or agent, stay.
        let (config, _tmp) = isolated_config();
        let others = vec![
            who("codex", Some(TEST_PROJECT), ProvenanceOrigin::Client),
            who("codex", Some(TEST_PROJECT), ProvenanceOrigin::Backfill),
            claimed(OTHER_PROJECT),
            who("codex", None, ProvenanceOrigin::Claimed),
            who("gemini", Some(TEST_PROJECT), ProvenanceOrigin::Claimed),
        ];
        let mut entries = vec![claimed(TEST_PROJECT)];
        entries.extend(others.clone());
        enqueue_attributed(&config, MANUAL_INGEST_LABEL, PENDING_TEXT, entries.clone());
        assert_eq!(only_pending_job(&config).provenance, Some(entries));
        assert_eq!(
            enqueue_event(&config, "codex", Some(TEST_PROJECT), PENDING_TEXT),
            EnqueueOutcome::SuppressedDuplicate
        );
        let job = only_pending_job(&config);
        let mut expected = others.clone();
        expected.push(hook(TEST_PROJECT));
        assert_eq!(job.provenance, Some(expected));
        // And the other way round: a `client` entry that joins a job whose
        // hook entry has its name is listed, a `claimed` one is not.
        let (config, _tmp) = isolated_config();
        enqueue_full_hook_event(&config, "codex", Some(TEST_PROJECT), PENDING_TEXT);
        let mut entries = vec![claimed(TEST_PROJECT)];
        entries.extend(others.clone());
        assert_eq!(
            enqueue_attributed(&config, MANUAL_INGEST_LABEL, PENDING_TEXT, entries),
            EnqueueOutcome::SuppressedDuplicate
        );
        let job = only_pending_job(&config);
        let mut expected = vec![hook(TEST_PROJECT)];
        expected.extend(others);
        assert_eq!(job.provenance, Some(expected));
        persist_full_job(&config, &job, docker_result()).unwrap();
        let rows = single_memory_rows(&config);
        assert!(rows.contains(&triple("codex", TEST_PROJECT, "client")));
        assert!(rows.contains(&triple("codex", TEST_PROJECT, "hook")));
        assert!(!rows.contains(&triple("codex", TEST_PROJECT, "claimed")));

        // A line that already holds such a pair records the trusted entry
        // only.
        let mut job = project_job(MemoryJobMode::Quick, Some(TEST_PROJECT));
        job.provenance = Some(vec![claimed(TEST_PROJECT), hook(TEST_PROJECT)]);
        assert_eq!(job_contributors(&job), vec![hook(TEST_PROJECT)]);
    }

    /// Entries that a downgrade makes equal are listed once: a `hook` and a
    /// `local` entry for one agent and project both become that agent's
    /// `claimed` entry when another firing's text replaces theirs.
    #[test]
    fn entries_made_equal_by_an_extension_downgrade_are_listed_once() {
        use crate::store::provenance::ProvenanceOrigin;
        let (config, _tmp) = isolated_config();
        let (base, extended) = growing_text();
        assert_eq!(
            enqueue_full_hook_event(&config, "codex", Some(TEST_PROJECT), &base),
            EnqueueOutcome::Enqueued
        );
        // A local ingest of the same bytes by the same agent in the same
        // project.
        assert_eq!(
            enqueue_attributed(
                &config,
                MANUAL_INGEST_LABEL,
                &base,
                vec![who("codex", Some(TEST_PROJECT), ProvenanceOrigin::Local)],
            ),
            EnqueueOutcome::SuppressedDuplicate
        );
        assert_eq!(
            only_pending_job(&config).provenance,
            Some(vec![
                who("codex", Some(TEST_PROJECT), ProvenanceOrigin::Hook),
                who("codex", Some(TEST_PROJECT), ProvenanceOrigin::Local),
            ])
        );
        assert_eq!(
            enqueue_full_hook_event(&config, "codex", Some(OTHER_PROJECT), &extended),
            EnqueueOutcome::Replaced
        );
        let job = only_pending_job(&config);
        assert_eq!(
            job.provenance,
            Some(vec![
                who("codex", Some(OTHER_PROJECT), ProvenanceOrigin::Hook),
                who("codex", Some(TEST_PROJECT), ProvenanceOrigin::Claimed),
            ])
        );
    }

    /// When a text is replaced at a full list, the contributors who supplied
    /// the replaced text stay (as `claimed`) and an unrelated `claimed` entry
    /// is the one that no longer fits.
    #[test]
    fn the_contributors_of_a_replaced_text_outlast_unrelated_claimed_entries() {
        use crate::store::provenance::ProvenanceOrigin;
        let (config, _tmp) = isolated_config();
        let (base, extended) = growing_text();
        let opening: String = base.chars().take(600).collect();
        assert_eq!(
            enqueue_full_hook_event(&config, "codex", Some(TEST_PROJECT), &base),
            EnqueueOutcome::Enqueued
        );
        for n in 0..MAX_JOB_CONTRIBUTORS - 1 {
            // Same opening, another ending: covered by the pending job.
            let text = format!("{opening}\nRemote note number {n}.");
            assert_eq!(
                enqueue_attributed(
                    &config,
                    &format!("remote-{n}"),
                    &text,
                    vec![who(&format!("remote-{n}"), None, ProvenanceOrigin::Claimed)],
                ),
                EnqueueOutcome::CoveredByPending
            );
        }
        assert_eq!(
            enqueue_attributed(
                &config,
                MANUAL_INGEST_LABEL,
                &base,
                vec![who("rein-cli", None, ProvenanceOrigin::Local)],
            ),
            EnqueueOutcome::SuppressedDuplicate
        );
        let full = only_pending_job(&config).provenance.unwrap();
        assert_eq!(full.len(), MAX_JOB_CONTRIBUTORS);
        assert_eq!(full[31], who("rein-cli", None, ProvenanceOrigin::Local));
        assert_eq!(full[30].agent.as_deref(), Some("remote-29"));

        assert_eq!(
            enqueue_full_hook_event(&config, "codex", Some(OTHER_PROJECT), &extended),
            EnqueueOutcome::Replaced
        );
        let list = only_pending_job(&config).provenance.unwrap();
        assert_eq!(list.len(), MAX_JOB_CONTRIBUTORS);
        // The author of the surviving text, then the two contributors of
        // the replaced text, then the rest in the order they had.
        assert_eq!(
            list[..3],
            [
                who("codex", Some(OTHER_PROJECT), ProvenanceOrigin::Hook),
                who("codex", Some(TEST_PROJECT), ProvenanceOrigin::Claimed),
                who("rein-cli", None, ProvenanceOrigin::Claimed),
            ]
        );
        assert_eq!(list[3].agent.as_deref(), Some("remote-0"));
        assert_eq!(list[31].agent.as_deref(), Some("remote-28"));

        // A trusted entry that arrives now displaces the last `claimed`
        // entry in list order, which is an unrelated one.
        assert_eq!(
            enqueue_attributed(
                &config,
                MANUAL_INGEST_LABEL,
                &extended,
                vec![who("rein-cli", Some(TEST_PROJECT), ProvenanceOrigin::Local)],
            ),
            EnqueueOutcome::SuppressedDuplicate
        );
        let list = only_pending_job(&config).provenance.unwrap();
        assert_eq!(list.len(), MAX_JOB_CONTRIBUTORS);
        assert_eq!(
            list[1..3],
            [
                who("codex", Some(TEST_PROJECT), ProvenanceOrigin::Claimed),
                who("rein-cli", None, ProvenanceOrigin::Claimed),
            ]
        );
        assert_eq!(list[30].agent.as_deref(), Some("remote-27"));
        assert_eq!(
            list[31],
            who("rein-cli", Some(TEST_PROJECT), ProvenanceOrigin::Local)
        );
    }

    /// Values in the three v1.6.0 keys that rein 1.5.x would have skipped
    /// without looking at them must not make the line unreadable now.
    #[test]
    fn a_line_stays_readable_whatever_the_new_keys_hold() {
        let mut job = project_job(MemoryJobMode::Quick, Some(TEST_PROJECT));
        job.text = PENDING_TEXT.to_string();
        let line = serde_json::to_string(&job).unwrap();
        let project = format!("\"project\":\"{TEST_PROJECT}\"");
        let list = format!(
            "\"provenance\":[{{\"agent\":\"codex\",\"project\":\"{TEST_PROJECT}\",\"origin\":\"hook\"}}]"
        );
        let flag = "\"hook_captured\":true";
        for part in [project.as_str(), list.as_str(), flag] {
            assert!(line.contains(part), "{part}");
        }
        // The list holds the project too; the key of the job comes first.
        let with_project =
            |value: &str| line.replacen(&project, &format!("\"project\":{value}"), 1);
        let with_list = |value: &str| line.replace(&list, &format!("\"provenance\":{value}"));
        let with_flag = |value: &str| line.replace(flag, &format!("\"hook_captured\":{value}"));
        let deep = format!("{}{}", "[".repeat(300), "]".repeat(300));
        let hook = vec![triple("codex", TEST_PROJECT, "hook")];
        let claimed = vec![triple("codex", TEST_PROJECT, "claimed")];
        let cases: Vec<(&str, String, Vec<(String, String, String)>)> = vec![
            // Deep nesting.
            ("deep list entry", with_list(&format!("[{deep}]")), vec![]),
            (
                "deep list",
                with_list(&format!("{{\"a\":{deep}}}")),
                claimed.clone(),
            ),
            ("deep project", with_project(&deep), hook.clone()),
            ("deep flag", with_flag(&deep), claimed.clone()),
            // A number no float can hold.
            ("huge number flag", with_flag("1e999"), claimed.clone()),
            ("huge number project", with_project("1e999"), hook.clone()),
            ("huge number list", with_list("-1e999"), claimed.clone()),
            (
                "huge number in an entry",
                line.replace(&list, &list.replace("{\"agent\"", "{\"n\":1e999,\"agent\"")),
                hook.clone(),
            ),
            // A lone surrogate.
            (
                "lone surrogate project",
                with_project("\"\\ud800\""),
                hook.clone(),
            ),
            (
                "lone surrogate entry",
                with_list("[{\"agent\":\"\\udc00\",\"origin\":\"hook\"}]"),
                vec![],
            ),
            // A key that occurs twice reads as absent.
            (
                "project twice",
                with_project(&format!("\"{TEST_PROJECT}\",\"project\":\"other\"")),
                hook.clone(),
            ),
            (
                "list twice",
                line.replace(&list, &format!("{list},{list}")),
                claimed.clone(),
            ),
            (
                "flag twice",
                with_flag("true,\"hook_captured\":true"),
                claimed.clone(),
            ),
        ];
        let unreadable: Vec<&str> = cases
            .iter()
            .filter(|(_, odd, _)| serde_json::from_str::<MemoryJob>(odd).is_err())
            .map(|(name, _, _)| *name)
            .collect();
        assert_eq!(unreadable, Vec::<&str>::new(), "lines that do not parse");
        // rein 1.5.x did not know the three keys and read every one of
        // these lines as a job.
        for (name, odd, _) in &cases {
            assert!(serde_json::from_str::<MemoryJobCore>(odd).is_ok(), "{name}");
        }
        for (name, odd, recorded) in &cases {
            assert_ne!(odd, &line, "{name}");
            assert_odd_line_is_still_a_job(name, odd, recorded);
        }
        // The project of such a line is gone with the odd value.
        for name in [
            "deep project",
            "huge number project",
            "lone surrogate project",
            "project twice",
        ] {
            let odd = &cases.iter().find(|case| case.0 == name).unwrap().1;
            assert_eq!(
                serde_json::from_str::<MemoryJob>(odd).unwrap().project,
                None,
                "{name}"
            );
        }
    }

    /// The most common outcome, a repeat of something already queued whose
    /// sender is already listed, leaves the queue file alone.
    #[cfg(unix)]
    #[test]
    fn a_suppressed_duplicate_that_adds_nobody_does_not_touch_the_queue_file() {
        use std::os::unix::fs::MetadataExt;
        let (config, _tmp) = isolated_config();
        let path = queue_path(&config);
        enqueue_event(&config, "codex", Some(TEST_PROJECT), PENDING_TEXT);
        enqueue_event(
            &config,
            "codex",
            Some(TEST_PROJECT),
            "Rotating the database credentials takes two steps and a restart.",
        );
        assert_eq!(
            enqueue_event(&config, "claude-code", Some(TEST_PROJECT), PENDING_TEXT),
            EnqueueOutcome::SuppressedDuplicate
        );
        let before = std::fs::read(&path).unwrap();
        let inode = std::fs::metadata(&path).unwrap().ino();
        for agent in ["codex", "claude-code", "Claude-Code@run2"] {
            assert_eq!(
                enqueue_event(&config, agent, Some(TEST_PROJECT), PENDING_TEXT),
                EnqueueOutcome::SuppressedDuplicate
            );
        }
        assert_eq!(std::fs::read(&path).unwrap(), before);
        assert_eq!(
            std::fs::metadata(&path).unwrap().ino(),
            inode,
            "the file was not replaced"
        );
        assert!(!path.with_extension("tmp-replace").exists());
    }

    /// A line whose text matches the event but which fails the full parse
    /// is passed over, and the scan goes on to the next matching line.
    #[test]
    fn crediting_passes_over_a_matching_line_that_fails_the_full_parse() {
        let (config, _tmp) = isolated_config();
        enqueue_event(&config, "codex", Some(TEST_PROJECT), PENDING_TEXT);
        let path = queue_path(&config);
        let good = std::fs::read_to_string(&path).unwrap();
        let not_a_job = serde_json::json!({ "text": PENDING_TEXT, "id": 7 }).to_string();
        std::fs::write(&path, format!("{good}{not_a_job}\n")).unwrap();
        assert_eq!(
            enqueue_event(&config, "claude-code", Some(TEST_PROJECT), PENDING_TEXT),
            EnqueueOutcome::SuppressedDuplicate
        );
        let after = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = after.lines().collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[1], not_a_job);
        let job: MemoryJob = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(
            job_triples(&job),
            vec![
                triple("claude-code", TEST_PROJECT, "hook"),
                triple("codex", TEST_PROJECT, "hook"),
            ]
        );
    }

    /// The drain writes a job it reschedules back through serde. For a line
    /// with a list and no capture flag that writes `"hook_captured":null`,
    /// which must still read as "no flag".
    #[test]
    fn a_rescheduled_line_without_a_capture_flag_still_has_no_flag() {
        use crate::store::provenance::ProvenanceOrigin;
        let (config, _tmp) = isolated_config();
        let mut value =
            serde_json::to_value(project_job(MemoryJobMode::Quick, Some(TEST_PROJECT))).unwrap();
        value.as_object_mut().unwrap().remove("hook_captured");
        let job: MemoryJob = serde_json::from_str(&value.to_string()).unwrap();
        assert_eq!(
            job.provenance,
            Some(vec![who(
                "codex",
                Some(TEST_PROJECT),
                ProvenanceOrigin::Hook
            )])
        );
        let written = serde_json::to_string(&reschedule_job(&config, job)).unwrap();
        assert!(written.contains("\"hook_captured\":null"), "{written}");
        let job: MemoryJob = serde_json::from_str(&written).unwrap();
        assert_eq!(job.attempts, 1);
        assert_eq!(job.hook_captured, None);
        persist_quick_job(&config, &job, vec![docker_item()]).unwrap();
        assert_eq!(
            single_memory_rows(&config),
            vec![triple("codex", TEST_PROJECT, "claimed")]
        );
    }

    /// A job that no hook queued can still hold a trusted entry (a local
    /// ingest, or a hook event with byte-identical text). When another
    /// caller's longer text replaces the job's text, that entry goes too.
    #[test]
    fn extension_of_a_job_no_hook_queued_downgrades_its_trusted_entries() {
        use crate::store::provenance::ProvenanceOrigin;
        let (config, _tmp) = isolated_config();
        let base =
            "User: we decided to use postgres for billing because sqlite locks.\n".repeat(40);
        let extended = format!("{base}Assistant: noted, migration plan saved.\n");
        assert_eq!(
            enqueue_attributed(
                &config,
                "codex",
                &base,
                vec![who("rein-cli", Some(TEST_PROJECT), ProvenanceOrigin::Local)],
            ),
            EnqueueOutcome::Enqueued
        );
        // A hook event with the same bytes keeps its origin on that job.
        assert_eq!(
            enqueue_event(&config, "gemini", Some(OTHER_PROJECT), &base),
            EnqueueOutcome::SuppressedDuplicate
        );
        assert_eq!(
            job_triples(&only_pending_job(&config)),
            vec![
                triple("gemini", OTHER_PROJECT, "hook"),
                triple("rein-cli", TEST_PROJECT, "local"),
            ]
        );
        assert_eq!(
            enqueue_attributed(
                &config,
                "codex",
                &extended,
                vec![who("claude-desktop", None, ProvenanceOrigin::Client)],
            ),
            EnqueueOutcome::Replaced
        );
        let job = only_pending_job(&config);
        assert_eq!(job.text, extended);
        assert_eq!(job.hook_captured, Some(false));
        assert_eq!(
            job_triples(&job),
            vec![
                triple("claude-desktop", "", "client"),
                triple("gemini", OTHER_PROJECT, "claimed"),
                triple("rein-cli", TEST_PROJECT, "claimed"),
            ]
        );
    }

    /// Downgrading never leaves the same contributor listed twice.
    #[test]
    fn a_downgraded_entry_merges_with_an_equal_claimed_entry() {
        use crate::store::provenance::ProvenanceOrigin;
        let (config, _tmp) = isolated_config();
        assert_eq!(
            enqueue_attributed(
                &config,
                MANUAL_INGEST_LABEL,
                PENDING_TEXT,
                vec![who("codex", Some(TEST_PROJECT), ProvenanceOrigin::Claimed)],
            ),
            EnqueueOutcome::Enqueued
        );
        assert_eq!(
            enqueue_event(&config, "codex", Some(TEST_PROJECT), SIMILAR_TEXT),
            EnqueueOutcome::CoveredByPending
        );
        let job = only_pending_job(&config);
        assert_eq!(job.provenance.as_ref().map(Vec::len), Some(1));
        assert_eq!(
            job_triples(&job),
            vec![triple("codex", TEST_PROJECT, "claimed")]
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

    /// On a hub none of the four queue workers claims its queue: the file
    /// is byte for byte what it was, nothing is in flight and nothing was
    /// dead-lettered. On an ordinary database the same line is taken out
    /// of the queue.
    #[tokio::test(flavor = "multi_thread")]
    async fn no_queue_worker_does_anything_on_a_hub() {
        type Paths = fn(&ReinConfig) -> [std::path::PathBuf; 3];
        let queues: [(&str, Paths); 4] = [
            ("memory", |c| {
                [queue_path(c), inflight_path(c), dead_letter_path(c)]
            }),
            ("cleanup", |c| {
                [
                    cleanup_queue_path(c),
                    cleanup_inflight_path(c),
                    cleanup_dead_letter_path(c),
                ]
            }),
            ("dedup", |c| {
                [
                    dedup_queue_path(c),
                    dedup_inflight_path(c),
                    dedup_dead_letter_path(c),
                ]
            }),
            ("merge_refinement", |c| {
                [
                    merge_refinement_queue_path(c),
                    merge_refinement_inflight_path(c),
                    merge_refinement_dead_letter_path(c),
                ]
            }),
        ];
        // A line no worker can read as a job: taking it needs no model.
        const LINE: &str = "{\"not\":\"a job\"}\n";
        for hub in [true, false] {
            for (name, paths) in queues {
                let (config, _tmp) = isolated_config();
                let store = config.open_store().unwrap();
                if hub {
                    crate::hub::state::set(
                        store.conn(),
                        crate::hub::state::KEY_ROLE,
                        crate::hub::server::ROLE_SERVER,
                    )
                    .unwrap();
                }
                let [queue, inflight, dead] = paths(&config);
                std::fs::write(&queue, LINE).unwrap();
                let drained = match name {
                    "memory" => drain_memory_queue(&config).await,
                    "cleanup" => drain_cleanup_queue(&config).await,
                    "dedup" => drain_dedup_queue(&config).await,
                    _ => drain_merge_refinement_queue(&config).await,
                };
                let left = std::fs::read_to_string(&queue).unwrap_or_default();
                if hub {
                    assert_eq!(drained.unwrap(), 0, "{name}");
                    assert_eq!(left, LINE, "{name}: the queue file changed on a hub");
                    assert!(!inflight.exists(), "{name}: claimed on a hub");
                    assert!(!dead.exists(), "{name}: dead-lettered on a hub");
                } else {
                    assert_ne!(left, LINE, "{name}: an ordinary worker left the line");
                }
            }
        }
    }
}
