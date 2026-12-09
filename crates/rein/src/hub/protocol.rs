//! Wire types of the hub push protocol. Provisional until the hub's handler
//! has been driven by this client.

use serde::{Deserialize, Serialize};

pub const HUB_PROTOCOL_VERSION: u32 = 1;

#[derive(Serialize, Deserialize)]
pub struct PushRequest {
    pub protocol: u32,
    pub items: Vec<PushItem>,
}

#[derive(Serialize, Deserialize)]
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

#[derive(Serialize, Deserialize)]
pub struct PushResult {
    pub origin_id: String,
    pub status: PushStatus,
    #[serde(default)]
    pub reason: Option<RejectReason>,
    /// The `rev` of the item this answers, when the hub echoes it.
    #[serde(default)]
    pub rev: Option<u64>,
}

#[derive(Serialize, Deserialize, PartialEq, Eq, Clone, Copy)]
#[serde(rename_all = "snake_case")]
pub enum PushStatus {
    Stored,
    Unchanged,
    Removed,
    Stale,
    Rejected,
}

#[derive(Serialize, Deserialize, PartialEq, Eq, Clone, Copy)]
#[serde(rename_all = "snake_case")]
pub enum RejectReason {
    TooLarge,
    Invalid,
    Unsupported,
    #[serde(other)]
    Other,
}
