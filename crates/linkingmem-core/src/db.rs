use std::path::Path;

use redb::{Database, ReadableDatabase, ReadableTable, ReadableTableMetadata};

use crate::error::{Error, Result};
use crate::model::{Direction, Edge, EdgeId, Node, NodeId};
use crate::schema::*;
use crate::value::Props;

/// An embedded vector + graph database stored in a single file.
///
/// Concurrency model mirrors SQLite in WAL mode: any number of concurrent
/// readers (each sees a consistent snapshot) and one writer at a time.
/// `LinkDb` is `Send + Sync`; share it via `Arc`.
pub struct LinkDb {
    db: Database,
}

impl LinkDb {
    /// Open the database at `path`, creating it if it does not exist.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let db = Database::create(path)?;
        let this = Self { db };
        this.init()?;
        Ok(this)
    }

    fn init(&self) -> Result<()> {
        let tx = self.db.begin_write()?;
        {
            let mut meta = tx.open_table(META)?;
            let existing = meta.get(META_FORMAT)?.map(|g| g.value());
            match existing {
                None => {
                    meta.insert(META_FORMAT, FORMAT_VERSION)?;
                    meta.insert(META_NEXT_NODE, 1)?;
                    meta.insert(META_NEXT_EDGE, 1)?;
                }
                Some(v) if v == FORMAT_VERSION => {}
                Some(found) => {
                    return Err(Error::FormatVersion {
                        found,
                        supported: FORMAT_VERSION,
                    })
                }
            }
            // Create every table up front so read transactions never hit
            // TableDoesNotExist on a fresh database.
            tx.open_table(NODES)?;
            tx.open_table(EDGES)?;
            tx.open_table(ADJ_OUT)?;
            tx.open_table(ADJ_IN)?;
            tx.open_table(NODE_KEYS)?;
            tx.open_table(NODE_LABEL)?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Start a read-only snapshot transaction.
    pub fn begin_read(&self) -> Result<ReadTx> {
        Ok(ReadTx {
            tx: self.db.begin_read()?,
        })
    }

    /// Start a write transaction. Blocks while another writer is active.
    /// Changes become visible to new readers only after [`WriteTx::commit`];
    /// dropping without committing rolls back.
    pub fn begin_write(&self) -> Result<WriteTx> {
        Ok(WriteTx {
            tx: self.db.begin_write()?,
        })
    }

    /// Reclaim free space in the file. Requires no open transactions.
    pub fn compact(&mut self) -> Result<bool> {
        Ok(self.db.compact()?)
    }
}

// ── shared read helpers (work on both read-only and writable tables) ─────────

fn read_node(nodes: &impl ReadableTable<u64, &'static [u8]>, id: NodeId) -> Result<Option<Node>> {
    let Some(g) = nodes.get(id.0)? else {
        return Ok(None);
    };
    let r: NodeRecord = decode(g.value())?;
    Ok(Some(Node {
        id,
        label: r.label,
        key: r.key,
        props: r.props,
    }))
}

fn read_edge(edges: &impl ReadableTable<u64, &'static [u8]>, id: EdgeId) -> Result<Option<Edge>> {
    let Some(g) = edges.get(id.0)? else {
        return Ok(None);
    };
    let r: EdgeRecord = decode(g.value())?;
    Ok(Some(Edge {
        id,
        from: NodeId(r.from),
        to: NodeId(r.to),
        label: r.label,
        weight: r.weight,
        props: r.props,
    }))
}

/// `(edge_id, other_node_id)` pairs adjacent to `node` in one adjacency table.
fn adjacent(
    adj: &impl ReadableTable<(u64, u64), u64>,
    node: NodeId,
) -> Result<Vec<(EdgeId, NodeId)>> {
    let mut out = Vec::new();
    for item in adj.range((node.0, 0)..=(node.0, u64::MAX))? {
        let (k, v) = item?;
        out.push((EdgeId(k.value().1), NodeId(v.value())));
    }
    Ok(out)
}

fn adjacent_dir(
    out_t: &impl ReadableTable<(u64, u64), u64>,
    in_t: &impl ReadableTable<(u64, u64), u64>,
    node: NodeId,
    dir: Direction,
) -> Result<Vec<(EdgeId, NodeId)>> {
    Ok(match dir {
        Direction::Out => adjacent(out_t, node)?,
        Direction::In => adjacent(in_t, node)?,
        Direction::Both => {
            let mut v = adjacent(out_t, node)?;
            // A self-loop appears in both tables; report it once.
            for (e, n) in adjacent(in_t, node)? {
                if n != node {
                    v.push((e, n));
                }
            }
            v
        }
    })
}

fn by_label(idx: &impl ReadableTable<(&'static str, u64), ()>, label: &str) -> Result<Vec<NodeId>> {
    let mut out = Vec::new();
    for item in idx.range((label, 0u64)..=(label, u64::MAX))? {
        let (k, _) = item?;
        out.push(NodeId(k.value().1));
    }
    Ok(out)
}

/// Generates the read API shared by `ReadTx` and `WriteTx`.
macro_rules! read_api {
    () => {
        /// Fetch a node by id.
        pub fn get_node(&self, id: NodeId) -> Result<Option<Node>> {
            read_node(&self.tx.open_table(NODES)?, id)
        }

        /// Fetch a node by its unique external key.
        pub fn get_node_by_key(&self, key: &str) -> Result<Option<Node>> {
            let id = self.tx.open_table(NODE_KEYS)?.get(key)?.map(|g| g.value());
            match id {
                Some(id) => self.get_node(NodeId(id)),
                None => Ok(None),
            }
        }

        /// Fetch an edge by id.
        pub fn get_edge(&self, id: EdgeId) -> Result<Option<Edge>> {
            read_edge(&self.tx.open_table(EDGES)?, id)
        }

        /// Edges incident to `node` in the given direction.
        pub fn edges(&self, node: NodeId, dir: Direction) -> Result<Vec<Edge>> {
            let pairs = adjacent_dir(
                &self.tx.open_table(ADJ_OUT)?,
                &self.tx.open_table(ADJ_IN)?,
                node,
                dir,
            )?;
            let edges = self.tx.open_table(EDGES)?;
            pairs
                .into_iter()
                .map(|(e, _)| read_edge(&edges, e)?.ok_or(Error::EdgeNotFound(e)))
                .collect()
        }

        /// Ids of nodes adjacent to `node` in the given direction
        /// (one entry per edge; may contain duplicates for parallel edges).
        pub fn neighbors(&self, node: NodeId, dir: Direction) -> Result<Vec<NodeId>> {
            Ok(adjacent_dir(
                &self.tx.open_table(ADJ_OUT)?,
                &self.tx.open_table(ADJ_IN)?,
                node,
                dir,
            )?
            .into_iter()
            .map(|(_, n)| n)
            .collect())
        }

        /// Ids of all nodes with the given label, in id order.
        pub fn nodes_by_label(&self, label: &str) -> Result<Vec<NodeId>> {
            by_label(&self.tx.open_table(NODE_LABEL)?, label)
        }

        pub fn node_count(&self) -> Result<u64> {
            Ok(self.tx.open_table(NODES)?.len()?)
        }

        pub fn edge_count(&self) -> Result<u64> {
            Ok(self.tx.open_table(EDGES)?.len()?)
        }
    };
}

// ── read transaction ─────────────────────────────────────────────────────────

/// Read-only snapshot. Sees only data committed before it was opened.
pub struct ReadTx {
    tx: redb::ReadTransaction,
}

impl ReadTx {
    read_api!();
}

// ── write transaction ────────────────────────────────────────────────────────

pub struct WriteTx {
    tx: redb::WriteTransaction,
}

impl WriteTx {
    read_api!();

    pub fn commit(self) -> Result<()> {
        Ok(self.tx.commit()?)
    }

    pub fn abort(self) -> Result<()> {
        Ok(self.tx.abort()?)
    }

    fn next_id(&self, counter: &str) -> Result<u64> {
        let mut meta = self.tx.open_table(META)?;
        let id = meta
            .get(counter)?
            .map(|g| g.value())
            .ok_or_else(|| Error::Corrupt(format!("missing meta counter {counter}")))?;
        meta.insert(counter, id + 1)?;
        Ok(id)
    }

    fn write_node(&self, id: NodeId, rec: &NodeRecord) -> Result<()> {
        self.tx
            .open_table(NODES)?
            .insert(id.0, encode(rec)?.as_slice())?;
        Ok(())
    }

    fn write_edge(&self, id: EdgeId, rec: &EdgeRecord) -> Result<()> {
        self.tx
            .open_table(EDGES)?
            .insert(id.0, encode(rec)?.as_slice())?;
        Ok(())
    }

    fn load_node(&self, id: NodeId) -> Result<NodeRecord> {
        let nodes = self.tx.open_table(NODES)?;
        let g = nodes.get(id.0)?.ok_or(Error::NodeNotFound(id))?;
        decode(g.value())
    }

    fn load_edge(&self, id: EdgeId) -> Result<EdgeRecord> {
        let edges = self.tx.open_table(EDGES)?;
        let g = edges.get(id.0)?.ok_or(Error::EdgeNotFound(id))?;
        decode(g.value())
    }

    fn node_exists(&self, id: NodeId) -> Result<bool> {
        Ok(self.tx.open_table(NODES)?.get(id.0)?.is_some())
    }

    // ── nodes ────────────────────────────────────────────────────────────────

    /// Insert a new node without an external key.
    pub fn insert_node(&self, label: &str, props: Props) -> Result<NodeId> {
        let id = NodeId(self.next_id(META_NEXT_NODE)?);
        self.write_node(
            id,
            &NodeRecord {
                label: label.to_owned(),
                key: None,
                props,
            },
        )?;
        self.tx.open_table(NODE_LABEL)?.insert((label, id.0), ())?;
        Ok(id)
    }

    /// Insert a node identified by a unique external `key`, or — if a node
    /// with that key already exists — replace its label and props in place
    /// (id and edges are preserved).
    pub fn upsert_node(&self, key: &str, label: &str, props: Props) -> Result<NodeId> {
        let existing = self.tx.open_table(NODE_KEYS)?.get(key)?.map(|g| g.value());
        let id = match existing {
            Some(raw) => {
                let id = NodeId(raw);
                let old = self.load_node(id)?;
                if old.label != label {
                    let mut idx = self.tx.open_table(NODE_LABEL)?;
                    idx.remove((old.label.as_str(), id.0))?;
                    idx.insert((label, id.0), ())?;
                }
                id
            }
            None => {
                let id = NodeId(self.next_id(META_NEXT_NODE)?);
                self.tx.open_table(NODE_KEYS)?.insert(key, id.0)?;
                self.tx.open_table(NODE_LABEL)?.insert((label, id.0), ())?;
                id
            }
        };
        self.write_node(
            id,
            &NodeRecord {
                label: label.to_owned(),
                key: Some(key.to_owned()),
                props,
            },
        )?;
        Ok(id)
    }

    /// Replace all props of a node.
    pub fn set_node_props(&self, id: NodeId, props: Props) -> Result<()> {
        let mut rec = self.load_node(id)?;
        rec.props = props;
        self.write_node(id, &rec)
    }

    /// Merge `props` into a node's props (given keys overwrite existing ones).
    pub fn merge_node_props(&self, id: NodeId, props: Props) -> Result<()> {
        let mut rec = self.load_node(id)?;
        rec.props.extend(props);
        self.write_node(id, &rec)
    }

    /// Delete a node and every edge incident to it.
    /// Returns `false` if the node did not exist.
    pub fn delete_node(&self, id: NodeId) -> Result<bool> {
        let rec = match self.load_node(id) {
            Ok(r) => r,
            Err(Error::NodeNotFound(_)) => return Ok(false),
            Err(e) => return Err(e),
        };
        let incident: Vec<EdgeId> = adjacent_dir(
            &self.tx.open_table(ADJ_OUT)?,
            &self.tx.open_table(ADJ_IN)?,
            id,
            Direction::Both,
        )?
        .into_iter()
        .map(|(e, _)| e)
        .collect();
        for e in incident {
            self.delete_edge(e)?;
        }
        if let Some(key) = &rec.key {
            self.tx.open_table(NODE_KEYS)?.remove(key.as_str())?;
        }
        self.tx
            .open_table(NODE_LABEL)?
            .remove((rec.label.as_str(), id.0))?;
        self.tx.open_table(NODES)?.remove(id.0)?;
        Ok(true)
    }

    // ── edges ────────────────────────────────────────────────────────────────

    /// Insert a directed edge `from → to`. Both endpoints must exist.
    pub fn insert_edge(
        &self,
        from: NodeId,
        to: NodeId,
        label: &str,
        weight: f32,
        props: Props,
    ) -> Result<EdgeId> {
        for n in [from, to] {
            if !self.node_exists(n)? {
                return Err(Error::NodeNotFound(n));
            }
        }
        let id = EdgeId(self.next_id(META_NEXT_EDGE)?);
        self.write_edge(
            id,
            &EdgeRecord {
                from: from.0,
                to: to.0,
                label: label.to_owned(),
                weight,
                props,
            },
        )?;
        self.tx.open_table(ADJ_OUT)?.insert((from.0, id.0), to.0)?;
        self.tx.open_table(ADJ_IN)?.insert((to.0, id.0), from.0)?;
        Ok(id)
    }

    /// Replace all props of an edge.
    pub fn set_edge_props(&self, id: EdgeId, props: Props) -> Result<()> {
        let mut rec = self.load_edge(id)?;
        rec.props = props;
        self.write_edge(id, &rec)
    }

    pub fn set_edge_weight(&self, id: EdgeId, weight: f32) -> Result<()> {
        let mut rec = self.load_edge(id)?;
        rec.weight = weight;
        self.write_edge(id, &rec)
    }

    /// Delete an edge. Returns `false` if it did not exist.
    pub fn delete_edge(&self, id: EdgeId) -> Result<bool> {
        let rec = match self.load_edge(id) {
            Ok(r) => r,
            Err(Error::EdgeNotFound(_)) => return Ok(false),
            Err(e) => return Err(e),
        };
        self.tx.open_table(ADJ_OUT)?.remove((rec.from, id.0))?;
        self.tx.open_table(ADJ_IN)?.remove((rec.to, id.0))?;
        self.tx.open_table(EDGES)?.remove(id.0)?;
        Ok(true)
    }
}
