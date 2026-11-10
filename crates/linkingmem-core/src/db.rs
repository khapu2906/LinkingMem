use std::cell::{OnceCell, RefCell};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex, RwLock};

use redb::{Database, ReadableDatabase, ReadableTable, ReadableTableMetadata};

use crate::error::{Error, Result};
use crate::graph::view::GraphView;
use crate::graph::{bfs, AdjEntry, Adjacency, Change, Traversal, Visit};
use crate::model::{Direction, Edge, EdgeId, Node, NodeId};
use crate::schema::*;
use crate::search::VecChange;
use crate::value::Props;
use crate::vector::hnsw::{Hnsw, HnswParams};

/// An embedded vector + graph database stored in a single file.
///
/// Concurrency model mirrors SQLite in WAL mode: any number of concurrent
/// readers (each sees a consistent snapshot) and one writer at a time.
/// `LinkDb` is `Send + Sync`; share it via `Arc`.
pub struct LinkDb {
    db: Database,
    pub(crate) opts: Options,
    pub(crate) opts_hnsw: HnswParams,
    /// Latest in-memory graph view (CSR + delta), if built.
    view: Mutex<Option<Arc<GraphView>>>,
    /// One ANN index per vector space, built at open and kept in sync with
    /// every commit (entries are generation-tagged for snapshot visibility).
    pub(crate) vectors: RwLock<HashMap<String, Hnsw>>,
    /// Commit generation of the last persisted index snapshot.
    pub(crate) last_checkpoint: AtomicU64,
    pub(crate) load_report: Mutex<Vec<(String, bool)>>,
}

impl Drop for LinkDb {
    fn drop(&mut self) {
        if self.opts.checkpoint_on_close {
            let _ = self.checkpoint();
        }
    }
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
    /// HNSW: max links per node on upper layers (layer 0 uses 2·m).
    pub hnsw_m: usize,
    /// HNSW: beam width while inserting.
    pub hnsw_ef_construction: usize,
    /// Default beam width for queries (`SearchQuery::ef` overrides it).
    pub ef_search: usize,
    /// Spaces with at most this many vectors are searched exactly.
    pub flat_search_threshold: usize,
    /// Persist vector indexes when the database is dropped, so the next open
    /// loads them instead of rebuilding. See [`LinkDb::checkpoint`].
    pub checkpoint_on_close: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            graph_cache: true,
            merge_min_ops: 1024,
            hnsw_m: 16,
            hnsw_ef_construction: 200,
            ef_search: 64,
            flat_search_threshold: 2048,
            checkpoint_on_close: true,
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
        let opts_hnsw = HnswParams {
            m: opts.hnsw_m.max(2),
            ef_construction: opts.hnsw_ef_construction.max(1),
            flat_threshold: opts.flat_search_threshold,
        };
        let this = Self {
            db,
            opts,
            opts_hnsw,
            view: Mutex::new(None),
            vectors: RwLock::new(HashMap::new()),
            last_checkpoint: AtomicU64::new(u64::MAX),
            load_report: Mutex::new(Vec::new()),
        };
        this.init()?;
        this.load_vectors()?;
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
            for k in [META_COMMIT_GEN, META_NEXT_SPACE] {
                if meta.get(k)?.is_none() {
                    meta.insert(k, if k == META_NEXT_SPACE { 1 } else { 0 })?;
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
            tx.open_table(SPACES)?;
            tx.open_table(VECTORS)?;
            tx.open_table(INDEXES)?;
            tx.open_table(PROP_IDX)?;
            tx.open_table(HNSW_SNAP)?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Start a read-only snapshot transaction.
    pub fn begin_read(&self) -> Result<ReadTx<'_>> {
        self.read_with(DbRef::Borrowed(self))
    }

    /// Start a write transaction. Blocks while another writer is active.
    /// Changes become visible to new readers only after [`WriteTx::commit`];
    /// dropping without committing rolls back.
    pub fn begin_write(&self) -> Result<WriteTx<'_>> {
        self.write_with(DbRef::Borrowed(self))
    }

    /// Like [`begin_read`](Self::begin_read), but the transaction keeps the
    /// database alive itself (no borrow) — for language bindings and other
    /// owners that cannot express lifetimes.
    pub fn begin_read_owned(self: &Arc<Self>) -> Result<ReadTx<'static>> {
        self.read_with(DbRef::Owned(self.clone()))
    }

    /// Owned counterpart of [`begin_write`](Self::begin_write).
    pub fn begin_write_owned(self: &Arc<Self>) -> Result<WriteTx<'static>> {
        self.write_with(DbRef::Owned(self.clone()))
    }

    fn read_with<'a>(&self, db: DbRef<'a>) -> Result<ReadTx<'a>> {
        let tx = self.db.begin_read()?;
        let gen = commit_gen(&tx.open_table(META)?)?;
        Ok(ReadTx {
            tx,
            db,
            gen,
            view: OnceCell::new(),
        })
    }

    fn write_with<'a>(&self, db: DbRef<'a>) -> Result<WriteTx<'a>> {
        Ok(WriteTx {
            tx: self.db.begin_write()?,
            db,
            changes: RefCell::new(Vec::new()),
            vec_changes: RefCell::new(Vec::new()),
        })
    }

    pub(crate) fn raw(&self) -> &Database {
        &self.db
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

/// A transaction's handle on its database: borrowed, or shared ownership.
pub(crate) enum DbRef<'a> {
    Borrowed(&'a LinkDb),
    Owned(Arc<LinkDb>),
}

impl std::ops::Deref for DbRef<'_> {
    type Target = LinkDb;
    fn deref(&self) -> &LinkDb {
        match self {
            DbRef::Borrowed(d) => d,
            DbRef::Owned(d) => d,
        }
    }
}

pub(crate) fn commit_gen(meta: &impl ReadableTable<&'static str, u64>) -> Result<u64> {
    Ok(meta.get(META_COMMIT_GEN)?.map(|g| g.value()).unwrap_or(0))
}

pub(crate) fn scan_adj(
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
pub(crate) struct TableAdj<O, I> {
    pub out: O,
    pub inn: I,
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

pub(crate) fn read_node(
    nodes: &impl ReadableTable<u64, &'static [u8]>,
    id: NodeId,
) -> Result<Option<Node>> {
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
    pub(crate) tx: redb::ReadTransaction,
    // declared after `tx` so the transaction is dropped before the database
    pub(crate) db: DbRef<'db>,
    pub(crate) gen: u64,
    view: OnceCell<Arc<GraphView>>,
}

impl ReadTx<'_> {
    read_api!();

    /// Breadth-first expansion from `seeds`. Seeds that do not exist are
    /// ignored. Uses the in-memory graph view when enabled.
    pub fn bfs(&self, seeds: &[NodeId], t: &Traversal) -> Result<Vec<Visit>> {
        let seeds = self.existing(seeds)?;
        self.with_adjacency(|adj| bfs(adj, &seeds, t))
    }

    /// Run `f` against the fastest adjacency source for this snapshot.
    pub(crate) fn with_adjacency<R>(
        &self,
        f: impl FnOnce(&dyn Adjacency) -> Result<R>,
    ) -> Result<R> {
        if !self.db.opts.graph_cache {
            return f(&TableAdj {
                out: self.tx.open_table(ADJ_OUT)?,
                inn: self.tx.open_table(ADJ_IN)?,
            });
        }
        let view = match self.view.get() {
            Some(v) => v.clone(),
            None => {
                let v = self.db.view_for(&self.tx, self.gen)?;
                self.view.get_or_init(|| v).clone()
            }
        };
        f(&*view)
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
    pub(crate) tx: redb::WriteTransaction,
    // declared after `tx` so the transaction is dropped before the database
    pub(crate) db: DbRef<'db>,
    changes: RefCell<Vec<Change>>,
    pub(crate) vec_changes: RefCell<Vec<VecChange>>,
}

impl WriteTx<'_> {
    read_api!();

    /// Breadth-first expansion that also sees this transaction's
    /// uncommitted changes.
    pub fn bfs(&self, seeds: &[NodeId], t: &Traversal) -> Result<Vec<Visit>> {
        self.table_bfs(seeds, t)
    }

    /// Commit atomically.
    ///
    /// Vector-index changes are applied *before* the storage commit, tagged
    /// with the new generation (so no existing reader can see them), and
    /// rolled back if the commit fails. Graph-view changes are replayed after.
    pub fn commit(self) -> Result<()> {
        let changes = self.changes.into_inner();
        let vec_changes = self.vec_changes.into_inner();
        if changes.is_empty() && vec_changes.is_empty() {
            return Ok(self.tx.commit()?);
        }
        let before = {
            let mut meta = self.tx.open_table(META)?;
            let g = commit_gen(&meta)?;
            meta.insert(META_COMMIT_GEN, g + 1)?;
            g
        };
        let undo = self.db.apply_vectors(before + 1, &vec_changes);
        if let Err(e) = self.tx.commit() {
            self.db.undo_vectors(undo);
            return Err(e.into());
        }
        if self.db.opts.graph_cache {
            self.db.after_commit(before, &changes);
        }
        Ok(())
    }

    pub fn abort(self) -> Result<()> {
        Ok(self.tx.abort()?)
    }

    pub(crate) fn next_id(&self, counter: &str) -> Result<u64> {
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

    pub(crate) fn node_exists(&self, id: NodeId) -> Result<bool> {
        Ok(self.tx.open_table(NODES)?.get(id.0)?.is_some())
    }

    // ── nodes ────────────────────────────────────────────────────────────────

    /// Insert a new node without an external key.
    pub fn insert_node(&self, label: &str, props: Props) -> Result<NodeId> {
        let id = NodeId(self.next_id(META_NEXT_NODE)?);
        self.index_props(id, &props, true)?;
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
                self.index_props(id, &old.props, false)?;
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
        self.index_props(id, &props, true)?;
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
        self.index_props(id, &rec.props, false)?;
        self.index_props(id, &props, true)?;
        rec.props = props;
        self.write_node(id, &rec)
    }

    /// Merge `props` into a node's props (given keys overwrite existing ones).
    pub fn merge_node_props(&self, id: NodeId, props: Props) -> Result<()> {
        let mut rec = self.load_node(id)?;
        self.index_props(id, &rec.props, false)?;
        rec.props.extend(props);
        self.index_props(id, &rec.props, true)?;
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
        self.remove_all_vectors(id)?;
        self.index_props(id, &rec.props, false)?;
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
