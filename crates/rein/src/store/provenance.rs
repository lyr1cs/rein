//! Which agent and which project contributed to a memory.
//!
//! Rows live in `memory_provenance` (schema v5) and are written only by
//! server code. Keywords are never read as provenance at runtime; the one
//! exception is the v5 migration backfill, which reads historical
//! `agent:<label>` keywords once.

use crate::types::*;

use super::SqliteStore;

/// Longest agent label stored, in characters.
const AGENT_LABEL_MAX_CHARS: usize = 64;

/// Label that hook paths use when the runtime could not be identified.
const UNKNOWN_AGENT_LABEL: &str = "unknown-agent";

/// Characters trimmed from both ends of a label. Kept as an explicit ASCII
/// set because SQLite's one-argument `trim()` strips spaces only while Rust's
/// `str::trim` strips all Unicode whitespace; the SQL form below names the
/// same six characters.
const LABEL_TRIM_CHARS: [char; 6] = ['\t', '\n', '\u{0b}', '\u{0c}', '\r', ' '];
const LABEL_TRIM_CHARS_SQL: &str = "char(9,10,11,12,13,32)";

/// Reduce an agent label to the form stored in `memory_provenance.agent`.
///
/// Trim, cut at the first `@` (a per-run subagent id such as
/// `codex:default@019f63b6` becomes `codex:default`), trim again, ASCII
/// lowercase, then cap at 64 characters. `None` when nothing is left or the
/// label is `unknown-agent`.
///
/// Lowercasing is ASCII-only on purpose: it must agree with SQLite's
/// `lower()`, which the migration backfill uses (see
/// [`collapse_agent_label_sql`]).
pub fn collapse_agent_label(label: &str) -> Option<String> {
    let trimmed = label.trim_matches(LABEL_TRIM_CHARS);
    let cut = match trimmed.find('@') {
        Some(at) => &trimmed[..at],
        None => trimmed,
    };
    let lowered = cut.trim_matches(LABEL_TRIM_CHARS).to_ascii_lowercase();
    if lowered.is_empty() || lowered == UNKNOWN_AGENT_LABEL {
        return None;
    }
    Some(lowered.chars().take(AGENT_LABEL_MAX_CHARS).collect())
}

/// SQL expression equivalent to [`collapse_agent_label`] applied to the SQL
/// expression `expr`; yields NULL where the Rust function returns `None`.
///
/// `expr` is spliced in several times, so pass a column reference, a bound
/// parameter or another side-effect-free expression — never caller data.
pub(crate) fn collapse_agent_label_sql(expr: &str) -> String {
    let ws = LABEL_TRIM_CHARS_SQL;
    let trimmed = format!("trim({expr}, {ws})");
    let cut = format!(
        "CASE WHEN instr({trimmed}, '@') > 0 \
         THEN substr({trimmed}, 1, instr({trimmed}, '@') - 1) ELSE {trimmed} END"
    );
    let lowered = format!("lower(trim({cut}, {ws}))");
    format!(
        "CASE WHEN {lowered} = '' OR {lowered} = '{UNKNOWN_AGENT_LABEL}' THEN NULL \
         ELSE substr({lowered}, 1, {AGENT_LABEL_MAX_CHARS}) END"
    )
}

/// The contributor of one write, as known to the server.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Provenance {
    pub agent: Option<String>,
    pub project: Option<String>,
}

/// One stored contributor of a memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProvenanceRow {
    /// Collapsed agent label; `""` = unknown.
    pub agent: String,
    /// Project id; `""` = unknown.
    pub project: String,
    pub first_seen: String,
    pub last_seen: String,
}

impl Provenance {
    /// Collapsed agent label and trimmed project; empty strings for unknown.
    pub fn normalized(&self) -> (String, String) {
        let agent = self
            .agent
            .as_deref()
            .and_then(collapse_agent_label)
            .unwrap_or_default();
        let project = self
            .project
            .as_deref()
            .map(str::trim)
            .unwrap_or_default()
            .to_string();
        (agent, project)
    }

    /// True when both the agent and the project are unknown after normalizing.
    pub fn is_empty(&self) -> bool {
        let (agent, project) = self.normalized();
        agent.is_empty() && project.is_empty()
    }
}

impl SqliteStore {
    /// Upsert one contributor for `memory_id`. A second call with the same
    /// (agent, project) only moves `last_seen`. Does nothing when both are
    /// unknown.
    ///
    /// Uses the store's own connection and opens no transaction, so it joins
    /// whatever transaction or savepoint the caller holds.
    pub fn record_provenance(&self, memory_id: &str, who: &Provenance) -> ReinResult<()> {
        self.record_provenance_at(memory_id, who, &chrono::Utc::now().to_rfc3339())
    }

    /// [`Self::record_provenance`] with the timestamp supplied by the caller.
    fn record_provenance_at(&self, memory_id: &str, who: &Provenance, now: &str) -> ReinResult<()> {
        let (agent, project) = who.normalized();
        if agent.is_empty() && project.is_empty() {
            return Ok(());
        }
        self.conn.execute(
            "INSERT INTO memory_provenance (memory_id, agent, project, first_seen, last_seen)
             VALUES (?1, ?2, ?3, ?4, ?4)
             ON CONFLICT(memory_id, agent, project) DO UPDATE SET
                 last_seen = MAX(last_seen, excluded.last_seen)",
            rusqlite::params![memory_id, agent, project, now],
        )?;
        Ok(())
    }

    /// Record `who` on `memory_id` and, when that memory has been superseded,
    /// on the live memory that now stands for it. A write can resolve to a
    /// superseded row; recording only there would lose the contributor when
    /// the row is pruned. Joins the caller's transaction like
    /// `record_provenance`.
    pub(crate) fn record_provenance_with_tip(
        &self,
        memory_id: &str,
        who: &Provenance,
    ) -> ReinResult<()> {
        if who.is_empty() {
            return Ok(());
        }
        self.record_provenance(memory_id, who)?;
        let tip = self.canonical_id_for(memory_id)?;
        if tip != memory_id {
            self.record_provenance(&tip, who)?;
        }
        Ok(())
    }

    /// Copy every row of `from` onto `to` (keeping the earlier `first_seen`
    /// and the later `last_seen` where a row already exists). `from` keeps
    /// its rows. Joins the caller's transaction like `record_provenance`.
    pub fn copy_provenance(&self, from: &str, to: &str) -> ReinResult<()> {
        if from == to {
            return Ok(());
        }
        // `WHERE true` keeps the parser from reading ON CONFLICT as a join
        // constraint of the SELECT.
        self.conn.execute(
            "INSERT INTO memory_provenance (memory_id, agent, project, first_seen, last_seen)
             SELECT ?2, agent, project, first_seen, last_seen
               FROM memory_provenance WHERE memory_id = ?1 AND true
             ON CONFLICT(memory_id, agent, project) DO UPDATE SET
                 first_seen = MIN(first_seen, excluded.first_seen),
                 last_seen = MAX(last_seen, excluded.last_seen)",
            rusqlite::params![from, to],
        )?;
        Ok(())
    }

    /// Rows for exactly this memory id, ordered by `first_seen` then agent
    /// then project.
    pub fn provenance_for(&self, memory_id: &str) -> ReinResult<Vec<ProvenanceRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT agent, project, first_seen, last_seen FROM memory_provenance
             WHERE memory_id = ?1 ORDER BY first_seen, agent, project",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![memory_id], |row| {
                Ok(ProvenanceRow {
                    agent: row.get(0)?,
                    project: row.get(1)?,
                    first_seen: row.get(2)?,
                    last_seen: row.get(3)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;

    const T1: &str = "2026-01-01T00:00:00+00:00";
    const T2: &str = "2026-02-01T00:00:00+00:00";
    const T3: &str = "2026-03-01T00:00:00+00:00";

    fn who(agent: Option<&str>, project: Option<&str>) -> Provenance {
        Provenance {
            agent: agent.map(str::to_string),
            project: project.map(str::to_string),
        }
    }

    fn row(agent: &str, project: &str, first_seen: &str, last_seen: &str) -> ProvenanceRow {
        ProvenanceRow {
            agent: agent.to_string(),
            project: project.to_string(),
            first_seen: first_seen.to_string(),
            last_seen: last_seen.to_string(),
        }
    }

    fn test_memory(id: &str) -> Memory {
        Memory {
            id: id.to_string(),
            layer: MemoryLayer::LTM,
            topic: "topic".to_string(),
            summary: "summary".to_string(),
            content: "content".to_string(),
            keywords: vec![],
            importance: Importance::High,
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
            status: MemoryStatus::default(),
            embedding: None,
            tier: MemoryTier::Warm,
            cluster_id: None,
            archival_summary: None,
            archival_summary_at: None,
            archival_summary_version: None,
            created_at: Utc::now(),
            updated_at: Utc::now(),
            last_accessed: Utc::now(),
        }
    }

    #[test]
    fn record_then_read_round_trips() {
        let store = SqliteStore::in_memory().unwrap();
        store
            .record_provenance_at("m1", &who(Some("codex"), Some("github.com/acme/app")), T1)
            .unwrap();
        assert_eq!(
            store.provenance_for("m1").unwrap(),
            vec![row("codex", "github.com/acme/app", T1, T1)]
        );
        assert!(store.provenance_for("other").unwrap().is_empty());

        // The public entry point stamps the current time.
        store
            .record_provenance("m2", &who(Some(" Claude-Code "), None))
            .unwrap();
        let rows = store.provenance_for("m2").unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].agent, "claude-code");
        assert_eq!(rows[0].project, "");
        assert_eq!(rows[0].first_seen, rows[0].last_seen);
        assert!(chrono::DateTime::parse_from_rfc3339(&rows[0].first_seen).is_ok());
    }

    #[test]
    fn recording_the_same_contributor_twice_keeps_one_row_and_moves_last_seen() {
        let store = SqliteStore::in_memory().unwrap();
        let codex = who(Some("codex"), Some("app"));
        store.record_provenance_at("m1", &codex, T1).unwrap();
        // The per-run suffix and case do not make a new contributor.
        store
            .record_provenance_at("m1", &who(Some("Codex@run2"), Some(" app ")), T2)
            .unwrap();
        assert_eq!(
            store.provenance_for("m1").unwrap(),
            vec![row("codex", "app", T1, T2)]
        );
        // An out-of-order write never moves last_seen backwards.
        store.record_provenance_at("m1", &codex, T1).unwrap();
        assert_eq!(
            store.provenance_for("m1").unwrap(),
            vec![row("codex", "app", T1, T2)]
        );
    }

    #[test]
    fn two_agents_on_one_memory_give_two_rows() {
        let store = SqliteStore::in_memory().unwrap();
        store
            .record_provenance_at("m1", &who(Some("codex"), Some("app")), T2)
            .unwrap();
        store
            .record_provenance_at("m1", &who(Some("claude-code"), Some("app")), T1)
            .unwrap();
        // Same agent in another project is a third contributor.
        store
            .record_provenance_at("m1", &who(Some("codex"), Some("lib")), T3)
            .unwrap();
        assert_eq!(
            store.provenance_for("m1").unwrap(),
            vec![
                row("claude-code", "app", T1, T1),
                row("codex", "app", T2, T2),
                row("codex", "lib", T3, T3),
            ]
        );
    }

    #[test]
    fn unknown_contributor_is_not_recorded() {
        let store = SqliteStore::in_memory().unwrap();
        assert!(Provenance::default().is_empty());
        assert!(who(Some("unknown-agent"), None).is_empty());
        assert!(who(Some("  "), Some("  ")).is_empty());
        store
            .record_provenance("m1", &Provenance::default())
            .unwrap();
        store
            .record_provenance("m1", &who(Some("unknown-agent"), None))
            .unwrap();
        store
            .record_provenance("m1", &who(Some("Unknown-Agent@x"), Some(" ")))
            .unwrap();
        assert!(store.provenance_for("m1").unwrap().is_empty());

        // A known project with an unknown agent is still worth a row.
        let project_only = who(Some("unknown-agent"), Some("app"));
        assert!(!project_only.is_empty());
        store.record_provenance_at("m1", &project_only, T1).unwrap();
        assert_eq!(
            store.provenance_for("m1").unwrap(),
            vec![row("", "app", T1, T1)]
        );
    }

    #[test]
    fn collapse_drops_the_per_run_subagent_id() {
        assert_eq!(
            collapse_agent_label("codex:default@019f63b6").as_deref(),
            Some("codex:default")
        );
        assert_eq!(
            collapse_agent_label("Claude-Code").as_deref(),
            Some("claude-code")
        );
        assert_eq!(collapse_agent_label("  "), None);
        assert_eq!(collapse_agent_label(""), None);
        assert_eq!(collapse_agent_label("@019f63b6"), None);
        assert_eq!(collapse_agent_label("unknown-agent"), None);
        assert_eq!(collapse_agent_label("Unknown-Agent@x"), None);
        assert_eq!(collapse_agent_label("a@b@c").as_deref(), Some("a"));
        assert_eq!(
            collapse_agent_label(&"A".repeat(80)).map(|s| s.chars().count()),
            Some(64)
        );
    }

    #[test]
    fn copy_keeps_source_rows_and_merges_timestamps() {
        let store = SqliteStore::in_memory().unwrap();
        let codex = who(Some("codex"), Some("app"));
        let claude = who(Some("claude-code"), Some("app"));
        let grok = who(Some("grok-build"), None);
        // Source: codex T1..T3, claude T2..T2.
        store.record_provenance_at("old", &codex, T1).unwrap();
        store.record_provenance_at("old", &codex, T3).unwrap();
        store.record_provenance_at("old", &claude, T2).unwrap();
        // Target already has codex T2..T2 and a contributor of its own.
        store.record_provenance_at("new", &codex, T2).unwrap();
        store.record_provenance_at("new", &grok, T3).unwrap();
        let source_before = store.provenance_for("old").unwrap();

        store.copy_provenance("old", "new").unwrap();

        assert_eq!(store.provenance_for("old").unwrap(), source_before);
        assert_eq!(
            store.provenance_for("new").unwrap(),
            vec![
                row("codex", "app", T1, T3),
                row("claude-code", "app", T2, T2),
                row("grok-build", "", T3, T3),
            ]
        );

        // Copying again, or onto itself, changes nothing.
        let target_before = store.provenance_for("new").unwrap();
        store.copy_provenance("old", "new").unwrap();
        store.copy_provenance("new", "new").unwrap();
        assert_eq!(store.provenance_for("new").unwrap(), target_before);
        // A source without rows is not an error.
        store.copy_provenance("missing", "new").unwrap();
        assert_eq!(store.provenance_for("new").unwrap(), target_before);
    }

    #[test]
    fn deleting_a_memory_removes_its_provenance() {
        let store = SqliteStore::in_memory().unwrap();
        let kept = store.store(test_memory("kept")).unwrap();
        let gone = store.store(test_memory("gone")).unwrap();
        let codex = who(Some("codex"), Some("app"));
        store.record_provenance(&kept, &codex).unwrap();
        store.record_provenance(&gone, &codex).unwrap();
        store
            .record_provenance(&gone, &who(Some("claude-code"), None))
            .unwrap();

        store.delete(&gone).unwrap();

        assert!(store.provenance_for(&gone).unwrap().is_empty());
        assert_eq!(store.provenance_for(&kept).unwrap().len(), 1);
    }

    #[test]
    fn sql_and_rust_collapse_agree() {
        let store = SqliteStore::in_memory().unwrap();
        let long = "Long-Label-".repeat(10);
        let long_multibyte = "é".repeat(70);
        let labels: Vec<&str> = vec![
            "",
            " ",
            "\t\n",
            "codex",
            "Claude-Code",
            "claude-code:Explore@a5521bf0",
            "codex:default@019f63b6",
            "  padded  ",
            "\tcodex\n",
            "\r\n codex:default @run\u{0b}\u{0c}",
            "@leading",
            " @ ",
            "a@b@c",
            "trailing@",
            "unknown-agent",
            "Unknown-Agent@x",
            " UNKNOWN-AGENT ",
            "unknown-agent-2",
            "inner space",
            "ÜPPER-Ünï",
            "\u{a0}nbsp\u{a0}",
            "名前@run",
            &long,
            &long_multibyte,
        ];
        let sql = format!("SELECT {}", collapse_agent_label_sql("?1"));
        for label in labels {
            let from_sql: Option<String> = store
                .conn
                .query_row(&sql, rusqlite::params![label], |r| r.get(0))
                .unwrap();
            assert_eq!(
                from_sql,
                collapse_agent_label(label),
                "label {label:?} collapses differently in SQL and Rust"
            );
        }
        // Spot checks so agreement cannot hide two equally wrong answers.
        assert_eq!(
            collapse_agent_label("\r\n codex:default @run").as_deref(),
            Some("codex:default")
        );
        assert_eq!(
            collapse_agent_label(&long).map(|s| s.chars().count()),
            Some(64)
        );
        assert_eq!(collapse_agent_label(&long_multibyte), Some("é".repeat(64)));
    }
}
