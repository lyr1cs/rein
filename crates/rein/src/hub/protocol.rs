//! Wire types of the hub push protocol, version 1: what a device sends
//! (`hub::push`) and what a hub answers (`hub::server::ingest`, behind
//! `POST /api/sync/push`). The end-to-end tests in `hub/server/e2e_tests.rs`
//! drive the one against the other.

use serde::{Deserialize, Serialize};

pub const HUB_PROTOCOL_VERSION: u32 = 1;

#[derive(Serialize, Deserialize)]
pub struct PushRequest {
    pub protocol: u32,
    pub items: Vec<PushItem>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PushResponse {
    pub protocol: u32,
    pub results: Vec<PushResult>,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum PushItem {
    Upsert {
        origin_id: String,
        rev: u64,
        content_hash: String,
        #[serde(default)]
        supersedes: Vec<String>,
        topic: String,
        summary: String,
        content: String,
        keywords: Vec<String>,
        importance: String,
        layer: String,
        source: String,
        created_at: String,
        updated_at: String,
        contributors: Vec<WireContributor>,
    },
    Withdraw {
        origin_id: String,
        rev: u64,
    },
    Forget {
        origin_id: String,
        rev: u64,
    },
}

#[derive(Serialize, Deserialize)]
pub struct WireContributor {
    pub agent: String,
    pub project: String,
    pub origin: String,
    pub first_seen: String,
    pub last_seen: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PushResult {
    pub origin_id: String,
    pub status: PushStatus,
    #[serde(default)]
    pub reason: Option<RejectReason>,
    /// The `rev` of the item this answers, when the hub echoes it.
    #[serde(default)]
    pub rev: Option<u64>,
    /// For an upsert that was applied (`stored` or `unchanged`): the ids of
    /// its `supersedes` that the hub did not remove, because the upsert's
    /// `rev` is not above the last `rev` the hub applied for that id. A hub
    /// MUST fill this in: an id it leaves out is taken for removed, and the
    /// device never mentions it again. An id that is named gets a
    /// `withdraw` of its own from the device. Empty or absent means every
    /// listed id was removed (or the hub did not hold it).
    #[serde(default)]
    pub not_removed: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq, Clone, Copy)]
#[serde(rename_all = "snake_case")]
pub enum PushStatus {
    Stored,
    Unchanged,
    Removed,
    Stale,
    Rejected,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq, Clone, Copy)]
#[serde(rename_all = "snake_case")]
pub enum RejectReason {
    TooLarge,
    Invalid,
    Unsupported,
    #[serde(other)]
    Other,
}
