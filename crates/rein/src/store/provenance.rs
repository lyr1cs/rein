//! Which agent and which project contributed to a memory.
//!
//! Rows live in `memory_provenance` (schema v5) and are written only by
//! server code. Each row says how it was established ([`ProvenanceOrigin`]). Keywords are never read as provenance at runtime; the one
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
/// lowercase, cap at 64 characters, then trim once more (the cap can end on
/// whitespace). `None` when nothing is left or the result is
/// `unknown-agent`. Collapsing a collapsed label returns it unchanged.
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
    let capped: String = lowered.chars().take(AGENT_LABEL_MAX_CHARS).collect();
    let collapsed = capped.trim_matches(LABEL_TRIM_CHARS);
    if collapsed.is_empty() || collapsed == UNKNOWN_AGENT_LABEL {
        return None;
    }
    Some(collapsed.to_string())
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
    let collapsed = format!("trim(substr({lowered}, 1, {AGENT_LABEL_MAX_CHARS}), {ws})");
    format!(
        "CASE WHEN {collapsed} = '' OR {collapsed} = '{UNKNOWN_AGENT_LABEL}' THEN NULL \
         ELSE {collapsed} END"
    )
}

/// How a provenance row was established, which is how far a reader can
/// trust its agent and project.
///
/// Serialized as its [`ProvenanceOrigin::as_str`] value. Reading accepts any
/// JSON value: a string this build does not know, and anything that is not
/// a string, becomes [`ProvenanceOrigin::Claimed`], the least trusted kind,
/// so a single unexpected entry cannot make a whole queued job unreadable.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProvenanceOrigin {
    /// Determined by rein's own hook runtime on this machine.
    Hook,
    /// A manual store, update or ingest by a local process (CLI or stdio
    /// MCP); the label is that process's runtime label.
    Local,
    /// The name the MCP client reported about itself (`clientInfo.name`).
    Client,
    /// A label supplied as a request parameter or carried inside submitted
    /// data. The default, so a constructor that forgets the origin can only
    /// produce the least trusted kind of row.
    #[default]
    Claimed,
    /// Derived from historical `agent:` keywords by the v5 migration.
    Backfill,
}

impl<'de> serde::Deserialize<'de> for ProvenanceOrigin {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        Ok(value
            .as_str()
            .and_then(Self::parse)
            .unwrap_or(Self::Claimed))
    }
}

impl ProvenanceOrigin {
    /// The value stored in `memory_provenance.origin`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hook => "hook",
            Self::Local => "local",
            Self::Client => "client",
            Self::Claimed => "claimed",
            Self::Backfill => "backfill",
        }
    }

    /// The origin a stored value names; `None` for anything else.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "hook" => Some(Self::Hook),
            "local" => Some(Self::Local),
            "client" => Some(Self::Client),
            "claimed" => Some(Self::Claimed),
            "backfill" => Some(Self::Backfill),
            _ => None,
        }
    }
}

/// The contributor of one write, as known to the server.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Provenance {
    #[serde(default)]
    pub agent: Option<String>,
    #[serde(default)]
    pub project: Option<String>,
    /// How `agent` and `project` were established.
    #[serde(default)]
    pub origin: ProvenanceOrigin,
}

/// One stored contributor of a memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProvenanceRow {
    /// Collapsed agent label; `""` = unknown.
    pub agent: String,
    /// Project id; `""` = unknown.
    pub project: String,
    /// How the row was established: a [`ProvenanceOrigin::as_str`] value.
    pub origin: String,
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
    /// (agent, project, origin) only moves `last_seen`. Does nothing when
    /// both the agent and the project are unknown.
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
            "INSERT INTO memory_provenance
                 (memory_id, agent, project, origin, first_seen, last_seen)
             VALUES (?1, ?2, ?3, ?4, ?5, ?5)
             ON CONFLICT(memory_id, agent, project, origin) DO UPDATE SET
                 last_seen = MAX(last_seen, excluded.last_seen)",
            rusqlite::params![memory_id, agent, project, who.origin.as_str(), now],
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
    /// and the later `last_seen` where a row already exists). A copied row
    /// keeps its origin. `from` keeps its rows. Joins the caller's transaction like `record_provenance`.
    pub fn copy_provenance(&self, from: &str, to: &str) -> ReinResult<()> {
        if from == to {
            return Ok(());
        }
        // `WHERE true` keeps the parser from reading ON CONFLICT as a join
        // constraint of the SELECT.
        self.conn.execute(
            "INSERT INTO memory_provenance
                 (memory_id, agent, project, origin, first_seen, last_seen)
             SELECT ?2, agent, project, origin, first_seen, last_seen
               FROM memory_provenance WHERE memory_id = ?1 AND true
             ON CONFLICT(memory_id, agent, project, origin) DO UPDATE SET
                 first_seen = MIN(first_seen, excluded.first_seen),
                 last_seen = MAX(last_seen, excluded.last_seen)",
            rusqlite::params![from, to],
        )?;
        Ok(())
    }

    /// Makes `rows` the whole provenance of `memory_id`: the rows it had
    /// are deleted and these are written as given, with their own
    /// `first_seen` and `last_seen`. Nothing is normalised or collapsed
    /// (unlike [`Self::record_provenance`]): the caller hands in rows that
    /// are already keyed by `(agent, project, origin)`, each key once. One
    /// transaction: the caller's when one is open, its own otherwise.
    ///
    /// The hub's replace path (`store/derived.rs`) is the one caller; the
    /// set it writes is the one derived from a group's upload records.
    pub(crate) fn replace_provenance(
        &self,
        memory_id: &str,
        rows: &[ProvenanceRow],
    ) -> ReinResult<()> {
        crate::hub::outbox::in_transaction(&self.conn, || {
            self.conn.execute(
                "DELETE FROM memory_provenance WHERE memory_id = ?1",
                rusqlite::params![memory_id],
            )?;
            let mut insert = self.conn.prepare_cached(
                "INSERT INTO memory_provenance
                     (memory_id, agent, project, origin, first_seen, last_seen)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            )?;
            for row in rows {
                insert.execute(rusqlite::params![
                    memory_id,
                    row.agent,
                    row.project,
                    row.origin,
                    row.first_seen,
                    row.last_seen
                ])?;
            }
            Ok(())
        })
    }

    /// Rows for exactly this memory id, ordered by `first_seen`, then agent,
    /// project and origin.
    pub(crate) fn provenance_for(&self, memory_id: &str) -> ReinResult<Vec<ProvenanceRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT agent, project, origin, first_seen, last_seen FROM memory_provenance
             WHERE memory_id = ?1 ORDER BY first_seen, agent, project, origin",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![memory_id], |row| {
                Ok(ProvenanceRow {
                    agent: row.get(0)?,
                    project: row.get(1)?,
                    origin: row.get(2)?,
                    first_seen: row.get(3)?,
                    last_seen: row.get(4)?,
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

    /// A contributor established by the hook runtime.
    fn who(agent: Option<&str>, project: Option<&str>) -> Provenance {
        who_from(agent, project, ProvenanceOrigin::Hook)
    }

    fn who_from(
        agent: Option<&str>,
        project: Option<&str>,
        origin: ProvenanceOrigin,
    ) -> Provenance {
        Provenance {
            agent: agent.map(str::to_string),
            project: project.map(str::to_string),
            origin,
        }
    }

    /// A stored row with origin `hook`.
    fn row(agent: &str, project: &str, first_seen: &str, last_seen: &str) -> ProvenanceRow {
        row_from(agent, project, "hook", first_seen, last_seen)
    }

    fn row_from(
        agent: &str,
        project: &str,
        origin: &str,
        first_seen: &str,
        last_seen: &str,
    ) -> ProvenanceRow {
        ProvenanceRow {
            agent: agent.to_string(),
            project: project.to_string(),
            origin: origin.to_string(),
            first_seen: first_seen.to_string(),
            last_seen: last_seen.to_string(),
        }
    }

    #[test]
    fn origin_round_trips_through_its_stored_value() {
        use ProvenanceOrigin::*;
        for origin in [Hook, Local, Client, Claimed, Backfill] {
            assert_eq!(ProvenanceOrigin::parse(origin.as_str()), Some(origin));
            assert_eq!(
                serde_json::to_value(origin).unwrap(),
                serde_json::Value::String(origin.as_str().to_string())
            );
        }
        assert_eq!(ProvenanceOrigin::parse(""), None);
        assert_eq!(ProvenanceOrigin::parse("Hook"), None);
        // A constructor that forgets the origin gets the least trusted one.
        assert_eq!(Provenance::default().origin, Claimed);
        let parsed: Provenance = serde_json::from_str(r#"{"agent":"codex"}"#).unwrap();
        assert_eq!(parsed, who_from(Some("codex"), None, Claimed));
    }

    #[test]
    fn an_unknown_origin_string_deserializes_as_claimed() {
        use ProvenanceOrigin::*;
        for (text, origin) in [
            ("hook", Hook),
            ("local", Local),
            ("client", Client),
            ("claimed", Claimed),
            ("backfill", Backfill),
            ("Hook", Claimed),
            ("", Claimed),
            ("verified-remote", Claimed),
        ] {
            let parsed: Provenance =
                serde_json::from_value(serde_json::json!({ "agent": "codex", "origin": text }))
                    .unwrap();
            assert_eq!(parsed.origin, origin, "origin {text:?}");
        }
    }

    /// A queue line with an origin of another JSON type must stay readable.
    #[test]
    fn an_origin_that_is_not_a_string_deserializes_as_claimed() {
        use serde_json::json;
        for value in [
            json!(null),
            json!(7),
            json!(1.5),
            json!(true),
            json!(["hook"]),
            json!({"origin": "hook"}),
        ] {
            let parsed: Provenance =
                serde_json::from_value(json!({ "agent": "codex", "origin": value }))
                    .unwrap_or_else(|e| panic!("origin {value}: {e}"));
            assert_eq!(
                parsed,
                who_from(Some("codex"), None, ProvenanceOrigin::Claimed),
                "origin {value}"
            );
        }
        let parsed: Provenance =
            serde_json::from_str(r#"{"agent":"codex","origin":"local"}"#).unwrap();
        assert_eq!(parsed.origin, ProvenanceOrigin::Local);
    }

    #[test]
    fn the_same_label_under_two_origins_gives_two_rows() {
        let store = SqliteStore::in_memory().unwrap();
        store
            .record_provenance_at(
                "m1",
                &who_from(Some("codex"), Some("app"), ProvenanceOrigin::Claimed),
                T1,
            )
            .unwrap();
        store
            .record_provenance_at(
                "m1",
                &who_from(Some("codex"), Some("app"), ProvenanceOrigin::Hook),
                T2,
            )
            .unwrap();
        // The same pair again moves only its own row.
        store
            .record_provenance_at(
                "m1",
                &who_from(Some("codex"), Some("app"), ProvenanceOrigin::Claimed),
                T3,
            )
            .unwrap();
        assert_eq!(
            store.provenance_for("m1").unwrap(),
            vec![
                row_from("codex", "app", "claimed", T1, T3),
                row_from("codex", "app", "hook", T2, T2),
            ]
        );
    }

    #[test]
    fn copy_keeps_each_row_origin() {
        let store = SqliteStore::in_memory().unwrap();
        for (origin, at) in [
            (ProvenanceOrigin::Client, T1),
            (ProvenanceOrigin::Claimed, T2),
            (ProvenanceOrigin::Local, T3),
        ] {
            store
                .record_provenance_at("old", &who_from(Some("codex"), None, origin), at)
                .unwrap();
        }
        // The target already holds the claimed row, earlier.
        store
            .record_provenance_at(
                "new",
                &who_from(Some("codex"), None, ProvenanceOrigin::Claimed),
                T1,
            )
            .unwrap();
        store.copy_provenance("old", "new").unwrap();
        assert_eq!(
            store.provenance_for("new").unwrap(),
            vec![
                row_from("codex", "", "claimed", T1, T2),
                row_from("codex", "", "client", T1, T1),
                row_from("codex", "", "local", T3, T3),
            ]
        );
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

    /// The hub's replace path: the rows become exactly the given set, with
    /// the given times and labels as they are, and other memories keep
    /// theirs.
    #[test]
    fn replace_makes_the_given_rows_the_whole_provenance() {
        let store = SqliteStore::in_memory().unwrap();
        store
            .record_provenance_at("m1", &who(Some("codex"), Some("old")), T1)
            .unwrap();
        store
            .record_provenance_at("m2", &who(Some("codex"), Some("other")), T1)
            .unwrap();
        // Not collapsed, not re-stamped, and a row without agent and
        // project is kept: the caller's set is written as it is.
        let rows = vec![row("", "", T2, T2), row("Codex-CLI:run-7", "app", T1, T2)];
        store.replace_provenance("m1", &rows).unwrap();
        assert_eq!(store.provenance_for("m1").unwrap(), {
            let mut expected = rows.clone();
            expected.reverse();
            expected
        });
        assert_eq!(
            store.provenance_for("m2").unwrap(),
            vec![row("codex", "other", T1, T1)]
        );
        store.replace_provenance("m1", &[]).unwrap();
        assert!(store.provenance_for("m1").unwrap().is_empty());
        assert!(store.conn().is_autocommit());

        // A row that cannot be written leaves the old set in place.
        store.replace_provenance("m1", &rows).unwrap();
        let twice = vec![row("a", "p", T1, T1), row("a", "p", T2, T2)];
        assert!(store.replace_provenance("m1", &twice).is_err());
        assert_eq!(store.provenance_for("m1").unwrap().len(), 2);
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
        assert_eq!(rows[0].origin, "hook");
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
        // Whitespace where the 64-character cut falls.
        let space_at_cut = format!("{} tail", "a".repeat(63));
        let spaces_before_cut = format!("{}\t \n tail", "B".repeat(60));
        let multibyte_space_at_cut = format!("{} é", "é".repeat(63));
        // Only the cut and the trim after it leave the unknown label.
        let unknown_after_cut = format!("unknown-agent{}x", " ".repeat(51));
        let labels: Vec<&str> = vec![
            &space_at_cut,
            &spaces_before_cut,
            &multibyte_space_at_cut,
            &unknown_after_cut,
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
            // Collapsing a collapsed label changes nothing, in both forms.
            let once = collapse_agent_label(label);
            if let Some(once) = &once {
                assert_eq!(
                    collapse_agent_label(once).as_ref(),
                    Some(once),
                    "label {label:?} is not stable under a second collapse"
                );
                let again_sql: Option<String> = store
                    .conn
                    .query_row(&sql, rusqlite::params![once], |r| r.get(0))
                    .unwrap();
                assert_eq!(again_sql.as_ref(), Some(once), "label {label:?} in SQL");
            }
        }
        assert_eq!(collapse_agent_label(&space_at_cut), Some("a".repeat(63)));
        assert_eq!(
            collapse_agent_label(&spaces_before_cut),
            Some("b".repeat(60))
        );
        assert_eq!(
            collapse_agent_label(&multibyte_space_at_cut),
            Some("é".repeat(63))
        );
        assert_eq!(collapse_agent_label(&unknown_after_cut), None);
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
