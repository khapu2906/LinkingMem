//! Graph traversal.
//!
//! Two interchangeable adjacency sources implement [`Adjacency`]:
//! - the redb adjacency tables (always correct, used inside write
//!   transactions and when the cache is disabled), and
//! - [`view::GraphView`], an in-memory CSR snapshot plus a small delta overlay
//!   (LSM-style), kept in sync incrementally on every commit.
//!
//! Both yield neighbours in ascending edge-id order, so traversal results are
//! identical regardless of the source.

pub(crate) mod view;

use std::collections::{HashSet, VecDeque};

use crate::error::Result;
use crate::model::{Direction, EdgeId, NodeId};

/// Options for a breadth-first traversal.
#[derive(Debug, Clone)]
pub struct Traversal {
    /// Maximum number of hops from the seeds (0 = seeds only).
    pub max_hops: u32,
    pub direction: Direction,
    /// Only follow edges whose label is in this set (`None` = all labels).
    pub edge_labels: Option<Vec<String>>,
    /// Stop once this many nodes (including seeds) have been visited.
    pub max_nodes: usize,
}

impl Default for Traversal {
    fn default() -> Self {
        Self {
            max_hops: 2,
            direction: Direction::Both,
            edge_labels: None,
            max_nodes: usize::MAX,
        }
    }
}

impl Traversal {
    pub fn hops(mut self, n: u32) -> Self {
        self.max_hops = n;
        self
    }
    pub fn direction(mut self, d: Direction) -> Self {
        self.direction = d;
        self
    }
    pub fn labels<I, S>(mut self, labels: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.edge_labels = Some(labels.into_iter().map(Into::into).collect());
        self
    }
    pub fn max_nodes(mut self, n: usize) -> Self {
        self.max_nodes = n;
        self
    }
}

/// A node reached by a traversal.
#[derive(Debug, Clone, PartialEq)]
pub struct Visit {
    pub node: NodeId,
    /// Distance in hops from the nearest seed.
    pub hops: u32,
    /// Edge through which the node was first reached (`None` for seeds).
    pub via: Option<EdgeId>,
    /// Weight of `via` (1.0 for seeds) — input for proximity scoring.
    pub weight: f32,
}

/// One adjacency entry as seen from a given node.
pub(crate) struct AdjEntry<'a> {
    pub edge: u64,
    pub other: u64,
    pub label: &'a str,
    pub weight: f32,
}

pub(crate) trait Adjacency {
    /// Call `f` for every edge incident to `node` in direction `dir`, in
    /// ascending edge-id order (outgoing first for `Both`; self-loops are
    /// reported once).
    fn for_each(&self, node: u64, dir: Direction, f: &mut dyn FnMut(AdjEntry<'_>)) -> Result<()>;
}

/// An edge mutation recorded by a write transaction, replayed onto the
/// in-memory graph view after commit.
#[derive(Debug, Clone)]
pub(crate) enum Change {
    Added {
        id: u64,
        from: u64,
        to: u64,
        label: String,
        weight: f32,
    },
    Removed {
        id: u64,
        from: u64,
        to: u64,
    },
    Weight {
        id: u64,
        from: u64,
        to: u64,
        weight: f32,
    },
}

/// Breadth-first expansion from `seeds` (assumed to exist, deduplicated here).
pub(crate) fn bfs(adj: &dyn Adjacency, seeds: &[NodeId], t: &Traversal) -> Result<Vec<Visit>> {
    let mut visited: HashSet<u64> = HashSet::new();
    let mut out: Vec<Visit> = Vec::new();
    let mut queue: VecDeque<(u64, u32)> = VecDeque::new();

    for &s in seeds {
        if out.len() >= t.max_nodes {
            return Ok(out);
        }
        if visited.insert(s.0) {
            queue.push_back((s.0, 0));
            out.push(Visit {
                node: s,
                hops: 0,
                via: None,
                weight: 1.0,
            });
        }
    }

    let allowed: Option<HashSet<&str>> = t
        .edge_labels
        .as_ref()
        .map(|v| v.iter().map(String::as_str).collect());

    while let Some((node, hops)) = queue.pop_front() {
        if hops >= t.max_hops || out.len() >= t.max_nodes {
            continue;
        }
        adj.for_each(node, t.direction, &mut |e| {
            if out.len() >= t.max_nodes {
                return;
            }
            if let Some(allowed) = &allowed {
                if !allowed.contains(e.label) {
                    return;
                }
            }
            if visited.insert(e.other) {
                queue.push_back((e.other, hops + 1));
                out.push(Visit {
                    node: NodeId(e.other),
                    hops: hops + 1,
                    via: Some(EdgeId(e.edge)),
                    weight: e.weight,
                });
            }
        })?;
    }
    Ok(out)
}
