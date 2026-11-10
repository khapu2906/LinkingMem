//! On-disk layout. Everything lives in a single redb file.
//!
//! | table        | key                 | value        |
//! |--------------|---------------------|--------------|
//! | `meta`       | &str                | u64          |
//! | `nodes`      | node_id             | NodeRecord   |
//! | `edges`      | edge_id             | EdgeRecord   |
//! | `adj_out`    | (from, edge_id)     | (to, label, weight)   |
//! | `adj_in`     | (to, edge_id)       | (from, label, weight) |
//! | `node_keys`  | key                 | node_id      |
//! | `node_label` | (label, node_id)    | ()           |

use crate::error::{Error, Result};
use crate::value::Props;
use redb::TableDefinition;
use serde::{de::DeserializeOwned, Deserialize, Serialize};

pub const FORMAT_VERSION: u64 = 1;

pub const META: TableDefinition<&str, u64> = TableDefinition::new("meta");
pub const NODES: TableDefinition<u64, &[u8]> = TableDefinition::new("nodes");
pub const EDGES: TableDefinition<u64, &[u8]> = TableDefinition::new("edges");
/// Adjacency value: (other endpoint, edge label, edge weight). Label and weight
/// are denormalised here so traversal never has to decode edge records.
pub type AdjValue = (u64, &'static str, f32);
pub const ADJ_OUT: TableDefinition<(u64, u64), AdjValue> = TableDefinition::new("adj_out");
pub const ADJ_IN: TableDefinition<(u64, u64), AdjValue> = TableDefinition::new("adj_in");
pub const NODE_KEYS: TableDefinition<&str, u64> = TableDefinition::new("node_keys");
pub const NODE_LABEL: TableDefinition<(&str, u64), ()> = TableDefinition::new("node_label");

pub const META_FORMAT: &str = "format_version";
pub const META_NEXT_NODE: &str = "next_node_id";
pub const META_NEXT_EDGE: &str = "next_edge_id";
/// Bumped on every commit that changes edges; ties the in-memory graph
/// cache to a specific database snapshot.
pub const META_GRAPH_GEN: &str = "graph_gen";

#[derive(Debug, Serialize, Deserialize)]
pub struct NodeRecord {
    pub label: String,
    pub key: Option<String>,
    pub props: Props,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct EdgeRecord {
    pub from: u64,
    pub to: u64,
    pub label: String,
    pub weight: f32,
    pub props: Props,
}

pub fn encode<T: Serialize>(v: &T) -> Result<Vec<u8>> {
    postcard::to_allocvec(v).map_err(|e| Error::Encode(e.to_string()))
}

pub fn decode<T: DeserializeOwned>(bytes: &[u8]) -> Result<T> {
    postcard::from_bytes(bytes).map_err(|e| Error::Corrupt(e.to_string()))
}
