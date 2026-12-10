//! The one memory a group of identical uploads stands for.
//!
//! [`derive`] is pure: no clock, no randomness, no I/O, and its result does
//! not depend on the order its input is given in. The structs here are
//! plain values; nothing in this file reads or writes the store.
//!
//! A group is the set of held uploads whose text is the same after trimming
//! ([`group_key`]). Its memory takes text, topic, summary and source from
//! the **lead**, the upload created first, and the union of everything
//! else.

use crate::types::{Importance, MemoryLayer, MemoryTier, Source};
use chrono::{DateTime, Utc};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// One contributor of an upload, as the device sent it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UploadContributor {
    pub agent: String,
    pub project: String,
    pub origin: String,
    /// RFC 3339, any spelling.
    pub first_seen: String,
    /// RFC 3339, any spelling.
    pub last_seen: String,
}

/// One held upload of a group: a row of `hub_uploads` with its
/// contributors. `(device_id, origin_id)` is unique within a group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeldUpload {
    pub device_id: String,
    pub origin_id: String,
    pub topic: String,
    pub summary: String,
    pub content: String,
    pub keywords: Vec<String>,
    pub importance: Importance,
    pub source: Source,
    /// RFC 3339, any spelling.
    pub created_at: String,
    pub contributors: Vec<UploadContributor>,
}

/// One provenance row of a derived memory. Timestamps are in the spelling
/// of [`instant_text`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DerivedProvenance {
    pub agent: String,
    pub project: String,
    pub origin: String,
    pub first_seen: String,
    pub last_seen: String,
}

/// The fields of the memory derived from a group.
#[derive(Debug, Clone, PartialEq)]
pub struct DerivedMemory {
    /// The lead's topic through `ops::normalize_topic_name`.
    pub topic: String,
    /// The lead's.
    pub summary: String,
    /// The lead's, trimmed of leading and trailing Unicode whitespace.
    pub content: String,
    /// Every upload's keywords, sorted, each once.
    pub keywords: Vec<String>,
    /// The highest of the uploads'.
    pub importance: Importance,
    /// The lead's.
    pub source: Source,
    /// Always `LTM`.
    pub layer: MemoryLayer,
    /// Always warm.
    pub tier: MemoryTier,
    /// Always 1.0.
    pub strength: f32,
    /// The earliest `created_at` of the uploads (the lead's), in the
    /// spelling of [`instant_text`].
    pub created_at: String,
    /// One row per `(agent, project, origin)` over all uploads, sorted by
    /// that key, with the earliest `first_seen` and the latest `last_seen`.
    pub provenance: Vec<DerivedProvenance>,
}

/// Why a group could not be derived. Names no upload and quotes no value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeriveError {
    /// A `created_at`, `first_seen` or `last_seen` is not an RFC 3339 time.
    Timestamp,
}

impl std::fmt::Display for DeriveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DeriveError::Timestamp => f.write_str("an upload holds a time that cannot be read"),
        }
    }
}

impl std::error::Error for DeriveError {}

/// The key of the group an upload with this text belongs to: the SHA-256,
/// in lower-case hex, of the text trimmed of leading and trailing Unicode
/// whitespace. Uploads with the same key state the same fact. Nothing else
/// is normalised: whitespace inside the text and letter case count.
pub fn group_key(content: &str) -> String {
    format!("{:x}", Sha256::digest(content.trim().as_bytes()))
}

/// The instant an RFC 3339 text names, whatever its spelling (`Z`,
/// `+00:00`, another offset). `None` for anything else.
pub fn parse_instant(text: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(text)
        .ok()
        .map(|at| at.with_timezone(&Utc))
}

/// The one spelling of an instant: UTC as `+00:00`, the way the store
/// writes `memories.created_at` and `memory_provenance` times
/// (`DateTime<Utc>::to_rfc3339`).
pub fn instant_text(at: DateTime<Utc>) -> String {
    at.to_rfc3339()
}

/// The memory a group stands for; `Ok(None)` when, and only when, the
/// group has no upload.
///
/// - The uploads are ordered by `(created_at, device_id, origin_id)`,
///   `created_at` compared as an instant; the first is the lead.
/// - `content`, `topic`, `summary` and `source` are the lead's (content
///   trimmed, topic through `normalize_topic_name`).
/// - `keywords` is the union of all, sorted, each once.
/// - `importance` is the highest; `layer`, `tier` and `strength` are fixed.
/// - `created_at` is the lead's instant.
/// - `provenance` is the union of all contributors by
///   `(agent, project, origin)`, with the earliest `first_seen` and the
///   latest `last_seen`, both compared as instants.
///
/// The result is the same for every order of `uploads`, of an upload's
/// keywords and of its contributors. A time that is not RFC 3339, anywhere
/// in the input, is an error for the whole group: no order is invented for
/// it, and the caller must not take it for an empty group.
pub fn derive(uploads: &[HeldUpload]) -> Result<Option<DerivedMemory>, DeriveError> {
    let instant = |text: &str| parse_instant(text).ok_or(DeriveError::Timestamp);
    let mut ordered = Vec::with_capacity(uploads.len());
    for upload in uploads {
        ordered.push((instant(&upload.created_at)?, upload));
    }
    // `(device_id, origin_id)` is unique in a group. The fields after it
    // only keep the order total for input that breaks that rule.
    ordered.sort_by(|(at_a, a), (at_b, b)| {
        (at_a, &a.device_id, &a.origin_id, &a.topic, &a.summary)
            .cmp(&(at_b, &b.device_id, &b.origin_id, &b.topic, &b.summary))
            .then_with(|| a.source.as_str().cmp(b.source.as_str()))
            .then_with(|| a.content.cmp(&b.content))
    });
    let Some((created_at, lead)) = ordered.first().copied() else {
        return Ok(None);
    };

    let mut keywords: Vec<String> = uploads
        .iter()
        .flat_map(|upload| upload.keywords.iter().cloned())
        .collect();
    keywords.sort();
    keywords.dedup();

    let importance = uploads
        .iter()
        .map(|upload| upload.importance)
        .max()
        .unwrap_or(lead.importance);

    // Keyed and therefore ordered by (agent, project, origin).
    let mut seen: BTreeMap<(&str, &str, &str), (DateTime<Utc>, DateTime<Utc>)> = BTreeMap::new();
    for contributor in uploads.iter().flat_map(|upload| &upload.contributors) {
        let first = instant(&contributor.first_seen)?;
        let last = instant(&contributor.last_seen)?;
        seen.entry((
            contributor.agent.as_str(),
            contributor.project.as_str(),
            contributor.origin.as_str(),
        ))
        .and_modify(|(earliest, latest)| {
            *earliest = (*earliest).min(first);
            *latest = (*latest).max(last);
        })
        .or_insert((first, last));
    }
    let provenance = seen
        .into_iter()
        .map(
            |((agent, project, origin), (first, last))| DerivedProvenance {
                agent: agent.to_string(),
                project: project.to_string(),
                origin: origin.to_string(),
                first_seen: instant_text(first),
                last_seen: instant_text(last),
            },
        )
        .collect();

    Ok(Some(DerivedMemory {
        topic: crate::ops::normalize_topic_name(&lead.topic),
        summary: lead.summary.clone(),
        content: lead.content.trim().to_string(),
        keywords,
        importance,
        source: lead.source,
        layer: MemoryLayer::LTM,
        tier: MemoryTier::Warm,
        strength: 1.0,
        created_at: instant_text(created_at),
        provenance,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contributor(agent: &str, project: &str, first: &str, last: &str) -> UploadContributor {
        UploadContributor {
            agent: agent.to_string(),
            project: project.to_string(),
            origin: "hook".to_string(),
            first_seen: first.to_string(),
            last_seen: last.to_string(),
        }
    }

    fn upload(device: &str, origin: &str, created_at: &str) -> HeldUpload {
        HeldUpload {
            device_id: device.to_string(),
            origin_id: origin.to_string(),
            topic: "Deploys".to_string(),
            summary: "VPN first".to_string(),
            content: "The deploy needs the VPN.".to_string(),
            keywords: vec![],
            importance: Importance::Medium,
            source: Source::Hook,
            created_at: created_at.to_string(),
            contributors: vec![],
        }
    }

    fn derived(uploads: &[HeldUpload]) -> DerivedMemory {
        derive(uploads)
            .expect("derivable")
            .expect("a group with uploads")
    }

    /// Five uploads of one text that differ in everything else: topic,
    /// summary, source, importance, overlapping keywords and contributors,
    /// two created at the same instant in different spellings, and one
    /// whose text carries surrounding whitespace.
    fn fixture() -> Vec<HeldUpload> {
        let mut a = upload("dev-b", "o-1", "2026-03-02T10:00:00+00:00");
        a.topic = "Deploy Notes".to_string();
        a.summary = "summary a".to_string();
        a.keywords = vec!["vpn".into(), "deploy".into(), "vpn".into()];
        a.importance = Importance::Low;
        a.contributors = vec![
            contributor(
                "codex",
                "app",
                "2026-03-02T10:00:00Z",
                "2026-03-05T00:00:00Z",
            ),
            contributor(
                "claude-code",
                "app",
                "2026-03-03T00:00:00Z",
                "2026-03-03T00:00:00Z",
            ),
        ];

        // The same instant as `a`, spelled with `Z`, from a device that
        // sorts before it.
        let mut b = upload("dev-a", "o-9", "2026-03-02T10:00:00Z");
        b.topic = "deploys / staging".to_string();
        b.summary = "summary b".to_string();
        b.source = Source::Manual;
        b.keywords = vec!["staging".into(), "deploy".into()];
        b.importance = Importance::High;
        b.contributors = vec![contributor(
            "codex",
            "app",
            "2026-03-01T09:00:00+00:00",
            "2026-03-04T00:00:00+00:00",
        )];

        // Later by wall clock text, earlier than `d` by instant.
        let mut c = upload("dev-a", "o-2", "2026-03-03T01:00:00+02:00");
        c.summary = "summary c".to_string();
        c.content = "  The deploy needs the VPN.\n".to_string();
        c.keywords = vec!["Deploy".into()];
        c.importance = Importance::Critical;
        c.contributors = vec![
            contributor(
                "codex",
                "other",
                "2026-03-02T23:00:00Z",
                "2026-03-02T23:00:00Z",
            ),
            UploadContributor {
                origin: "claimed".to_string(),
                ..contributor(
                    "codex",
                    "app",
                    "2026-02-01T00:00:00Z",
                    "2026-02-02T00:00:00Z",
                )
            },
        ];

        let mut d = upload("dev-c", "o-1", "2026-03-02T23:30:00.250Z");
        d.summary = "summary d".to_string();
        d.source = Source::Proxy;
        d.keywords = vec!["vpn".into(), "access".into()];
        d.contributors = vec![contributor(
            "codex",
            "app",
            "2026-03-06T00:00:00+01:00",
            "2026-03-06T12:00:00+01:00",
        )];

        let mut e = upload("dev-b", "o-0", "2026-03-04T00:00:00Z");
        e.summary = "summary e".to_string();
        e.importance = Importance::High;

        vec![a, b, c, d, e]
    }

    /// Every ordering of `items`, by Heap's algorithm.
    fn permutations<T: Clone>(items: &[T]) -> Vec<Vec<T>> {
        fn heap<T: Clone>(k: usize, items: &mut Vec<T>, out: &mut Vec<Vec<T>>) {
            if k <= 1 {
                out.push(items.clone());
                return;
            }
            for i in 0..k {
                heap(k - 1, items, out);
                let swap = if k.is_multiple_of(2) { i } else { 0 };
                items.swap(swap, k - 1);
            }
        }
        let mut out = Vec::new();
        heap(items.len(), &mut items.to_vec(), &mut out);
        out
    }

    #[test]
    fn permutations_helper_lists_every_ordering_once() {
        let all = permutations(&[1, 2, 3, 4]);
        assert_eq!(all.len(), 24);
        let distinct: std::collections::BTreeSet<_> = all.into_iter().collect();
        assert_eq!(distinct.len(), 24);
    }

    #[test]
    fn an_empty_group_derives_nothing() {
        assert_eq!(derive(&[]), Ok(None));
    }

    #[test]
    fn the_fixture_derives_what_the_rules_say() {
        let got = derived(&fixture());
        // `a` and `b` were created at the same instant; `dev-a` sorts first.
        assert_eq!(got.topic, "deploys-staging");
        assert_eq!(got.summary, "summary b");
        assert_eq!(got.source, Source::Manual);
        assert_eq!(got.content, "The deploy needs the VPN.");
        assert_eq!(
            got.keywords,
            ["Deploy", "access", "deploy", "staging", "vpn"]
        );
        assert_eq!(got.importance, Importance::Critical);
        assert_eq!(got.layer, MemoryLayer::LTM);
        assert_eq!(got.tier, MemoryTier::Warm);
        assert_eq!(got.strength, 1.0);
        assert_eq!(got.created_at, "2026-03-02T10:00:00+00:00");
        let row =
            |agent: &str, project: &str, origin: &str, first: &str, last: &str| DerivedProvenance {
                agent: agent.to_string(),
                project: project.to_string(),
                origin: origin.to_string(),
                first_seen: first.to_string(),
                last_seen: last.to_string(),
            };
        assert_eq!(
            got.provenance,
            [
                row(
                    "claude-code",
                    "app",
                    "hook",
                    "2026-03-03T00:00:00+00:00",
                    "2026-03-03T00:00:00+00:00"
                ),
                // The same agent and project under another origin is
                // another row.
                row(
                    "codex",
                    "app",
                    "claimed",
                    "2026-02-01T00:00:00+00:00",
                    "2026-02-02T00:00:00+00:00"
                ),
                // Three uploads name this one: earliest first_seen (b),
                // latest last_seen (d, 12:00+01:00).
                row(
                    "codex",
                    "app",
                    "hook",
                    "2026-03-01T09:00:00+00:00",
                    "2026-03-06T11:00:00+00:00"
                ),
                row(
                    "codex",
                    "other",
                    "hook",
                    "2026-03-02T23:00:00+00:00",
                    "2026-03-02T23:00:00+00:00"
                ),
            ]
        );
    }

    #[test]
    fn every_permutation_of_up_to_five_uploads_derives_the_same() {
        let all = fixture();
        // Every non-empty subset, in every order.
        for mask in 1u32..(1 << all.len()) {
            let subset: Vec<HeldUpload> = all
                .iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, upload)| upload.clone())
                .collect();
            let expected = derived(&subset);
            for order in permutations(&subset) {
                assert_eq!(derived(&order), expected, "subset {mask:05b}");
            }
        }
        // The order of keywords and contributors inside an upload does not
        // matter either.
        let mut reversed = all.clone();
        for upload in &mut reversed {
            upload.keywords.reverse();
            upload.contributors.reverse();
        }
        assert_eq!(derived(&reversed), derived(&all));
    }

    #[test]
    fn deriving_after_a_removal_equals_deriving_the_remaining_set() {
        let all = fixture();
        for removed in 0..all.len() {
            let mut rest = all.clone();
            rest.remove(removed);
            let fresh: Vec<HeldUpload> = all
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != removed)
                .map(|(_, upload)| upload.clone())
                .rev()
                .collect();
            assert_eq!(derived(&rest), derived(&fresh), "without upload {removed}");
        }

        // What a removal takes with it. Without the lead `b`: the next
        // upload leads, the keyword only `b` had is gone, and the earliest
        // first_seen, which was `b`'s, moves.
        let without_b: Vec<HeldUpload> = all
            .iter()
            .filter(|upload| upload.origin_id != "o-9")
            .cloned()
            .collect();
        let got = derived(&without_b);
        assert_eq!(got.topic, "deploy-notes");
        assert_eq!(got.summary, "summary a");
        assert_eq!(got.source, Source::Hook);
        assert_eq!(got.keywords, ["Deploy", "access", "deploy", "vpn"]);
        let codex_app_hook = got
            .provenance
            .iter()
            .find(|row| row.agent == "codex" && row.project == "app" && row.origin == "hook")
            .unwrap();
        assert_eq!(codex_app_hook.first_seen, "2026-03-02T10:00:00+00:00");
        assert_eq!(codex_app_hook.last_seen, "2026-03-06T11:00:00+00:00");

        // Without `c`: importance falls to the next highest, and the
        // contributors only `c` named are gone.
        let without_c: Vec<HeldUpload> = all
            .iter()
            .filter(|upload| upload.origin_id != "o-2")
            .cloned()
            .collect();
        let got = derived(&without_c);
        assert_eq!(got.importance, Importance::High);
        assert_eq!(got.keywords, ["access", "deploy", "staging", "vpn"]);
        assert_eq!(got.provenance.len(), 2);
        assert!(got.provenance.iter().all(|row| row.origin == "hook"));

        // Without `d`: the latest last_seen shrinks to `a`'s.
        let without_d: Vec<HeldUpload> = all
            .iter()
            .filter(|upload| upload.device_id != "dev-c")
            .cloned()
            .collect();
        let got = derived(&without_d);
        let codex_app_hook = got
            .provenance
            .iter()
            .find(|row| row.agent == "codex" && row.project == "app" && row.origin == "hook")
            .unwrap();
        assert_eq!(codex_app_hook.last_seen, "2026-03-05T00:00:00+00:00");

        // The last one standing is the memory; none left is none.
        let only_e = derived(&all[4..]);
        assert_eq!(only_e.summary, "summary e");
        assert_eq!(only_e.created_at, "2026-03-04T00:00:00+00:00");
        assert!(only_e.provenance.is_empty());
        assert_eq!(derive(&[]), Ok(None));
    }

    #[test]
    fn uploads_are_ordered_by_instant_not_by_spelling() {
        let lead_of = |uploads: &[HeldUpload]| derived(uploads).summary;
        let named = |device: &str, at: &str| {
            let mut upload = upload(device, "o", at);
            upload.summary = device.to_string();
            upload
        };
        // Equal instants: the device id decides, whichever spelling each
        // has. As text, `+00:00` sorts before `Z`.
        for (first, second) in [
            ("2026-01-01T00:00:00Z", "2026-01-01T00:00:00+00:00"),
            ("2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00Z"),
        ] {
            let uploads = [named("dev-b", second), named("dev-a", first)];
            assert_eq!(lead_of(&uploads), "dev-a");
            assert_eq!(derived(&uploads).created_at, "2026-01-01T00:00:00+00:00");
        }
        // A fraction of a second: as text `.5+00:00` sorts before `Z`.
        let uploads = [
            named("dev-a", "2026-01-01T00:00:00.5+00:00"),
            named("dev-b", "2026-01-01T00:00:00Z"),
        ];
        assert_eq!(lead_of(&uploads), "dev-b");
        // Another offset: 08:00+09:00 is the day before 00:30Z.
        let uploads = [
            named("dev-a", "2026-01-01T00:30:00Z"),
            named("dev-b", "2026-01-01T08:00:00+09:00"),
        ];
        assert_eq!(lead_of(&uploads), "dev-b");
        assert_eq!(derived(&uploads).created_at, "2025-12-31T23:00:00+00:00");
        // The origin id breaks a tie on one device.
        let mut second = named("dev-a", "2026-01-01T00:00:00Z");
        second.origin_id = "n".to_string();
        second.summary = "n".to_string();
        let uploads = [named("dev-a", "2026-01-01T00:00:00+00:00"), second];
        assert_eq!(lead_of(&uploads), "n");
    }

    #[test]
    fn provenance_times_are_compared_as_instants() {
        let mut one = upload("dev-a", "o", "2026-01-01T00:00:00Z");
        // As text the first of these is the smaller first_seen and the
        // larger last_seen; by instant it is neither.
        one.contributors = vec![contributor(
            "codex",
            "app",
            "2026-01-02T00:00:00.5+00:00",
            "2026-01-03T04:00:00+02:00",
        )];
        let mut two = upload("dev-b", "o", "2026-01-01T00:00:00Z");
        two.contributors = vec![contributor(
            "codex",
            "app",
            "2026-01-02T00:00:00Z",
            "2026-01-03T03:00:00Z",
        )];
        let got = derived(&[one, two]);
        assert_eq!(got.provenance.len(), 1);
        assert_eq!(got.provenance[0].first_seen, "2026-01-02T00:00:00+00:00");
        assert_eq!(got.provenance[0].last_seen, "2026-01-03T03:00:00+00:00");
    }

    #[test]
    fn keywords_are_a_sorted_union_without_duplicates() {
        let mut one = upload("dev-a", "o", "2026-01-01T00:00:00Z");
        one.keywords = vec!["zeta".into(), "alpha".into(), "zeta".into()];
        let mut two = upload("dev-b", "o", "2026-01-02T00:00:00Z");
        two.keywords = vec!["mid".into(), "alpha".into(), "Alpha".into()];
        assert_eq!(
            derived(&[one, two]).keywords,
            ["Alpha", "alpha", "mid", "zeta"]
        );
    }

    #[test]
    fn the_highest_importance_wins_wherever_it_is() {
        let levels = [
            Importance::Low,
            Importance::Medium,
            Importance::High,
            Importance::Critical,
        ];
        for (i, highest) in levels.iter().enumerate() {
            for lead_is_highest in [true, false] {
                let mut uploads = Vec::new();
                for (n, level) in levels[..=i].iter().enumerate() {
                    let day = if lead_is_highest { 20 - n } else { 10 + n };
                    let mut upload = upload(
                        "dev-a",
                        &format!("o-{n}"),
                        &format!("2026-01-{day}T00:00:00Z"),
                    );
                    upload.importance = *level;
                    uploads.push(upload);
                }
                assert_eq!(derived(&uploads).importance, *highest);
            }
        }
    }

    #[test]
    fn a_time_that_cannot_be_read_is_an_error_and_never_no_memory() {
        let good = upload("dev-a", "o", "2026-01-01T00:00:00Z");
        let mut bad_created = upload("dev-b", "o", "yesterday");
        assert_eq!(
            derive(&[good.clone(), bad_created.clone()]),
            Err(DeriveError::Timestamp)
        );
        bad_created.created_at = "2026-01-01 00:00:00".to_string();
        assert_eq!(derive(&[bad_created]), Err(DeriveError::Timestamp));
        for (first, last) in [("", "2026-01-01T00:00:00Z"), ("2026-01-01T00:00:00Z", "x")] {
            let mut bad_seen = good.clone();
            bad_seen.contributors = vec![contributor("codex", "app", first, last)];
            assert_eq!(derive(&[bad_seen]), Err(DeriveError::Timestamp));
        }
        // The error says nothing of what it read.
        let text = DeriveError::Timestamp.to_string();
        assert!(!text.contains("yesterday") && !text.contains("dev-b"));
    }

    #[test]
    fn instants_have_one_spelling() {
        for (text, normalised) in [
            ("2026-01-01T00:00:00Z", "2026-01-01T00:00:00+00:00"),
            ("2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00"),
            ("2026-01-01T09:00:00+09:00", "2026-01-01T00:00:00+00:00"),
            ("2026-01-01T00:00:00.250Z", "2026-01-01T00:00:00.250+00:00"),
        ] {
            let at = parse_instant(text).expect(text);
            assert_eq!(instant_text(at), normalised);
            // The spelling the store writes for `memories.created_at`.
            assert_eq!(instant_text(at), at.to_rfc3339());
        }
        assert!(parse_instant("2026-01-01").is_none());
        assert!(parse_instant("").is_none());
    }

    #[test]
    fn group_key_is_the_sha256_of_the_trimmed_text() {
        // FIPS 180-2 test vector.
        assert_eq!(
            group_key("abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let key = "45ad192caa197a1201406c851f6c08b6f2de7ab64b24a5e1b4098fd086ba35fa";
        assert_eq!(group_key("The deploy needs the VPN."), key);
        // Leading and trailing Unicode whitespace does not count: space,
        // tab, newline, no-break space, ideographic space.
        assert_eq!(
            group_key(" \t\u{a0}\u{3000}The deploy needs the VPN.\r\n\u{3000}"),
            key
        );
        // Whitespace inside the text, and case, do.
        assert_ne!(group_key("The deploy  needs the VPN."), key);
        assert_ne!(group_key("the deploy needs the VPN."), key);
        assert_eq!(group_key(""), group_key(" \n"));
        // The fixture's uploads are one group.
        let keys: std::collections::BTreeSet<String> = fixture()
            .iter()
            .map(|upload| group_key(&upload.content))
            .collect();
        assert_eq!(keys.len(), 1);
    }
}
