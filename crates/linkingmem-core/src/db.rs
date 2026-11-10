use std::cell::{OnceCell, RefCell};
use std::path::Path;
use std::sync::{Arc, Mutex};

use redb::{Database, ReadableDatabase, ReadableTable, ReadableTableMetadata};

use crate::error::{Error, Result};
use crate::graph::view::GraphView;
use crate::graph::{bfs, AdjEntry, Adjacency, Change, Traversal, Visit};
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
    opts: Options,
    /// Latest in-memory graph view (CSR + delta), if built.
    view: Mutex<Option<Arc<GraphView>>>,
}

/// Tuning knobs for [`LinkDb::open_with`].
#[derive(Debug, Clone)]
pub struct Options {
    /// Keep an in-memory CSR + delta view of the graph for fast traversal.
    /// When `false`, traversals read the on-disk adjacency tables directly.
    pub graph_cache: bool,
    /// Fold the delta into a new CSR once it holds at least
    /// `max(merge_min_ops, csr_edges / 8)` edge mutations.
    pub merge_min_ops: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            graph_cache: true,
            merge_min_ops: 1024,
        }
    }
}

impl LinkDb {
    /// Open the database at `path`, creating it if it does not exist.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with(path, Options::default())
    }

    pub fn open_with(path: impl AsRef<Path>, opts: Options) -> Result<Self> {
        let db = Database::create(path)?;
        let this = Self {
            db,
            opts,
            view: Mutex::new(None),
        };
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
            if meta.get(META_GRAPH_GEN)?.is_none() {
                meta.insert(META_GRAPH_GEN, 0)?;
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
    pub fn begin_read(&self) -> Result<ReadTx<'_>> {
        let tx = self.db.begin_read()?;
        let gen = graph_gen(&tx.open_table(META)?)?;
        Ok(ReadTx {
            tx,
            db: self,
            gen,
            view: OnceCell::new(),
        })
    }

    /// Start a write transaction. Blocks while another writer is active.
    /// Changes become visible to new readers only after [`WriteTx::commit`];
    /// dropping without committing rolls back.
    pub fn begin_write(&self) -> Result<WriteTx<'_>> {
        Ok(WriteTx {
            tx: self.db.begin_write()?,
            db: self,
            changes: RefCell::new(Vec::new()),
        })
    }

    /// Reclaim free space in the file. Requires no open transactions.
    pub fn compact(&mut self) -> Result<bool> {
        Ok(self.db.compact()?)
    }

    /// The cached view if it matches `gen`, otherwise one built from `tx`
    /// (installed as the shared view when it is newer than the current one).
    fn view_for(&self, tx: &redb::ReadTransaction, gen: u64) -> Result<Arc<GraphView>> {
        if let Some(v) = self.view.lock().unwrap().as_ref() {
            if v.gen == gen {
                return Ok(v.clone());
            }
        }
        let adj = tx.open_table(ADJ_OUT)?;
        let mut rows = Vec::new();
        for item in adj.iter()? {
            let (k, v) = item?;
            let (from, id) = k.value();
            let (to, label, weight) = v.value();
            rows.push((id, from, to, label.to_owned(), weight));
        }
        let built = Arc::new(GraphView::build(
            gen,
            rows.iter()
                .map(|(i, f, t, l, w)| (*i, *f, *t, l.as_str(), *w)),
        ));
        let mut slot = self.view.lock().unwrap();
        if slot.as_ref().is_none_or(|v| v.gen < gen) {
            *slot = Some(built.clone());
        }
        Ok(built)
    }

    /// Replay a committed transaction's edge changes onto the cached view.
    fn after_commit(&self, before: u64, changes: &[Change]) {
        let base = match self.view.lock().unwrap().as_ref() {
            Some(v) if v.gen == before => v.clone(),
            _ => return, // no view, or stale: it will be rebuilt on demand
        };
        let mut next = base.apply(before + 1, changes);
        if next.delta_ops() >= self.opts.merge_min_ops.max(next.csr_edges() / 8) {
            next = next.merged();
        }
        let mut slot = self.view.lock().unwrap();
        // another commit may have raced us between the two locks
        if slot.as_ref().is_some_and(|v| v.gen == before) {
            *slot = Some(Arc::new(next));
        }
    }
}

fn graph_gen(meta: &impl ReadableTable<&'static str, u64>) -> Result<u64> {
    Ok(meta.get(META_GRAPH_GEN)?.map(|g| g.value()).unwrap_or(0))
}

fn scan_adj(
    t: &impl ReadableTable<(u64, u64), AdjValue>,
    node: u64,
    skip_self: bool,
    f: &mut dyn FnMut(AdjEntry<'_>),
) -> Result<()> {
    for item in t.range((node, 0)..=(node, u64::MAX))? {
        let (k, v) = item?;
        let (other, label, weight) = v.value();
        if skip_self && other == node {
            continue;
        }
        f(AdjEntry {
            edge: k.value().1,
            other,
            label,
            weight,
        });
    }
    Ok(())
}

/// Traversal over the on-disk adjacency tables.
struct TableAdj<O, I> {
    out: O,
    inn: I,
}

impl<O, I> Adjacency for TableAdj<O, I>
where
    O: ReadableTable<(u64, u64), AdjValue>,
    I: ReadableTable<(u64, u64), AdjValue>,
{
    fn for_each(&self, node: u64, dir: Direction, f: &mut dyn FnMut(AdjEntry<'_>)) -> Result<()> {
        match dir {
            Direction::Out => scan_adj(&self.out, node, false, f),
            Direction::In => scan_adj(&self.inn, node, false, f),
            Direction::Both => {
                scan_adj(&self.out, node, false, f)?;
                scan_adj(&self.inn, node, true, f)
            }
        }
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
    adj: &impl ReadableTable<(u64, u64), AdjValue>,
    node: NodeId,
) -> Result<Vec<(EdgeId, NodeId)>> {
    let mut out = Vec::new();
    for item in adj.range((node.0, 0)..=(node.0, u64::MAX))? {
        let (k, v) = item?;
        out.push((EdgeId(k.value().1), NodeId(v.value().0)));
    }
    Ok(out)
}

fn adjacent_dir(
    out_t: &impl ReadableTable<(u64, u64), AdjValue>,
    in_t: &impl ReadableTable<(u64, u64), AdjValue>,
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

        /// Seeds that exist, in input order.
        fn existing(&self, seeds: &[NodeId]) -> Result<Vec<NodeId>> {
            let nodes = self.tx.open_table(NODES)?;
            let mut out = Vec::with_capacity(seeds.len());
            for &s in seeds {
                if nodes.get(s.0)?.is_some() {
                    out.push(s);
                }
            }
            Ok(out)
        }

        fn table_bfs(&self, seeds: &[NodeId], t: &Traversal) -> Result<Vec<Visit>> {
            let adj = TableAdj {
                out: self.tx.open_table(ADJ_OUT)?,
                inn: self.tx.open_table(ADJ_IN)?,
            };
            bfs(&adj, &self.existing(seeds)?, t)
        }
    };
}

// ── read transaction ─────────────────────────────────────────────────────────

/// Read-only snapshot. Sees only data committed before it was opened.
pub struct ReadTx<'db> {
    tx: redb::ReadTransaction,
    db: &'db LinkDb,
    gen: u64,
    view: OnceCell<Arc<GraphView>>,
}

impl ReadTx<'_> {
    read_api!();

    /// Breadth-first expansion from `seeds`. Seeds that do not exist are
    /// ignored. Uses the in-memory graph view when enabled.
    pub fn bfs(&self, seeds: &[NodeId], t: &Traversal) -> Result<Vec<Visit>> {
        if !self.db.opts.graph_cache {
            return self.table_bfs(seeds, t);
        }
        let view = match self.view.get() {
            Some(v) => v.clone(),
            None => {
                let v = self.db.view_for(&self.tx, self.gen)?;
                self.view.get_or_init(|| v).clone()
            }
        };
        bfs(&*view, &self.existing(seeds)?, t)
    }

    /// BFS that always reads the on-disk tables (bypasses the graph cache).
    /// Exposed for testing and benchmarking.
    #[doc(hidden)]
    pub fn bfs_uncached(&self, seeds: &[NodeId], t: &Traversal) -> Result<Vec<Visit>> {
        self.table_bfs(seeds, t)
    }
}

// ── write transaction ────────────────────────────────────────────────────────

pub struct WriteTx<'db> {
    tx: redb::WriteTransaction,
    db: &'db LinkDb,
    changes: RefCell<Vec<Change>>,
}

impl WriteTx<'_> {
    read_api!();

    /// Breadth-first expansion that also sees this transaction's
    /// uncommitted changes.
    pub fn bfs(&self, seeds: &[NodeId], t: &Traversal) -> Result<Vec<Visit>> {
        self.table_bfs(seeds, t)
    }

    pub fn commit(self) -> Result<()> {
        let changes = self.changes.into_inner();
        if changes.is_empty() {
            return Ok(self.tx.commit()?);
        }
        let before = {
            let mut meta = self.tx.open_table(META)?;
            let g = graph_gen(&meta)?;
            meta.insert(META_GRAPH_GEN, g + 1)?;
            g
        };
        self.tx.commit()?;
        if self.db.opts.graph_cache {
            self.db.after_commit(before, &changes);
        }
        Ok(())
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
        self.tx
            .open_table(ADJ_OUT)?
            .insert((from.0, id.0), (to.0, label, weight))?;
        self.tx
            .open_table(ADJ_IN)?
            .insert((to.0, id.0), (from.0, label, weight))?;
        self.changes.borrow_mut().push(Change::Added {
            id: id.0,
            from: from.0,
            to: to.0,
            label: label.to_owned(),
            weight,
        });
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
        self.write_edge(id, &rec)?;
        let label = rec.label.as_str();
        self.tx
            .open_table(ADJ_OUT)?
            .insert((rec.from, id.0), (rec.to, label, weight))?;
        self.tx
            .open_table(ADJ_IN)?
            .insert((rec.to, id.0), (rec.from, label, weight))?;
        self.changes.borrow_mut().push(Change::Weight {
            id: id.0,
            from: rec.from,
            to: rec.to,
            weight,
        });
        Ok(())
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
        self.changes.borrow_mut().push(Change::Removed {
            id: id.0,
            from: rec.from,
            to: rec.to,
        });
        Ok(true)
    }
}
