//! Vector spaces, k-NN search with filters, and hybrid (vector + graph) retrieval.

use std::cell::RefCell;
use std::collections::HashMap;

use redb::{ReadableDatabase, ReadableTable};

use std::sync::atomic::Ordering;

use crate::db::{commit_gen, read_node, LinkDb, ReadTx, WriteTx};
use crate::error::{Error, Result};
use crate::filter::Filter;
use crate::graph::{Traversal, Visit};
use crate::model::{Direction, EdgeId, NodeId};
use crate::schema::*;
use crate::vector::hnsw::{Hnsw, Undo};
use crate::vector::{from_bytes, normalize, to_bytes, Metric, SpaceInfo};

// ── public query types ───────────────────────────────────────────────────────

/// k-nearest-neighbour query against one vector space.
#[derive(Debug, Clone)]
pub struct SearchQuery<'a> {
    pub space: &'a str,
    pub vector: &'a [f32],
    pub k: usize,
    /// Beam width (recall/speed trade-off). `None` = `Options::ef_search`.
    pub ef: Option<usize>,
    /// Only nodes matching this predicate are returned.
    pub filter: Option<Filter>,
}

impl<'a> SearchQuery<'a> {
    pub fn new(space: &'a str, vector: &'a [f32]) -> Self {
        Self {
            space,
            vector,
            k: 10,
            ef: None,
            filter: None,
        }
    }
    pub fn k(mut self, k: usize) -> Self {
        self.k = k;
        self
    }
    pub fn ef(mut self, ef: usize) -> Self {
        self.ef = Some(ef);
        self
    }
    pub fn filter(mut self, f: Filter) -> Self {
        self.filter = Some(f);
        self
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    pub node: NodeId,
    /// Metric distance (lower is closer).
    pub distance: f32,
    /// Higher is closer; cosine similarity for cosine spaces.
    pub similarity: f32,
}

/// Weights of `score = α·similarity + β·proximity + γ·node_weight`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scoring {
    pub alpha: f32,
    pub beta: f32,
    pub gamma: f32,
}

impl Scoring {
    pub fn balanced() -> Self {
        Self {
            alpha: 0.5,
            beta: 0.3,
            gamma: 0.2,
        }
    }
    pub fn semantic() -> Self {
        Self {
            alpha: 0.7,
            beta: 0.2,
            gamma: 0.1,
        }
    }
    pub fn relationship() -> Self {
        Self {
            alpha: 0.3,
            beta: 0.6,
            gamma: 0.1,
        }
    }
    pub fn entity() -> Self {
        Self {
            alpha: 0.4,
            beta: 0.2,
            gamma: 0.4,
        }
    }
}

impl Default for Scoring {
    fn default() -> Self {
        Self::balanced()
    }
}

/// Vector search → graph expansion → re-ranking.
#[derive(Debug, Clone)]
pub struct HybridQuery<'a> {
    /// Seed retrieval. Its filter also applies to expanded nodes.
    pub search: SearchQuery<'a>,
    pub expand: Traversal,
    pub scoring: Scoring,
    /// Max results returned after scoring.
    pub limit: usize,
}

impl<'a> HybridQuery<'a> {
    pub fn new(search: SearchQuery<'a>) -> Self {
        Self {
            search,
            expand: Traversal::default().hops(1).max_nodes(200),
            scoring: Scoring::default(),
            limit: 20,
        }
    }
    pub fn expand(mut self, t: Traversal) -> Self {
        self.expand = t;
        self
    }
    pub fn scoring(mut self, s: Scoring) -> Self {
        self.scoring = s;
        self
    }
    pub fn limit(mut self, n: usize) -> Self {
        self.limit = n;
        self
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Scored {
    pub node: NodeId,
    pub score: f32,
    /// Similarity to the query (0 if the node has no vector in the space).
    pub similarity: f32,
    pub hops: u32,
    pub via: Option<EdgeId>,
    pub is_seed: bool,
}

/// Degree-based importance in [0, 1): `deg / (deg + 8)`. Saturating, so it
/// needs no global max and is stable as the graph grows.
fn node_weight(degree: usize) -> f32 {
    degree as f32 / (degree as f32 + 8.0)
}

// ── index maintenance ────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub(crate) enum VecChange {
    Space {
        name: String,
        dim: usize,
        metric: Metric,
    },
    Upsert {
        space: String,
        node: u64,
        v: Vec<f32>,
    },
    Remove {
        space: String,
        node: u64,
    },
}

pub(crate) enum VecUndo {
    Space(String),
    Index(String, Undo),
}

impl LinkDb {
    /// Load every space's index at open: from its persisted snapshot when
    /// that snapshot matches the current commit generation, otherwise by
    /// rebuilding from the stored vectors (then checkpointing).
    pub(crate) fn load_vectors(&self) -> Result<()> {
        let tx = self.db_read()?;
        let gen = commit_gen(&tx.open_table(META)?)?;
        let spaces = tx.open_table(SPACES)?;
        let vectors = tx.open_table(VECTORS)?;
        let snaps = tx.open_table(HNSW_SNAP)?;
        let mut map = HashMap::new();
        let mut report = Vec::new();
        let mut rebuilt = false;
        for item in spaces.iter()? {
            let (name, rec) = item?;
            let rec: SpaceRecord = decode(rec.value())?;
            let (dim, metric) = (rec.dim as usize, rec.metric);
            let mut live: Vec<(u64, Vec<f32>)> = Vec::new();
            for v in vectors.range((rec.id, 0)..=(rec.id, u64::MAX))? {
                let (k, v) = v?;
                live.push((k.value().1, from_bytes(v.value())));
            }
            let mut bytes = Vec::new();
            for c in snaps.range((rec.id, 0)..=(rec.id, u32::MAX))? {
                bytes.extend_from_slice(c?.1.value());
            }
            let snap = if bytes.is_empty() {
                None
            } else {
                Hnsw::deserialize(
                    &bytes,
                    dim,
                    metric,
                    self.opts_hnsw,
                    gen,
                    live.iter().cloned(),
                )
            };
            let from_snapshot = snap.is_some();
            let h = snap.unwrap_or_else(|| {
                let mut h = Hnsw::new(dim, metric, self.opts_hnsw);
                for (id, v) in &live {
                    h.insert(*id, v, 0);
                }
                rebuilt |= !live.is_empty();
                h
            });
            report.push((name.value().to_owned(), from_snapshot));
            map.insert(name.value().to_owned(), h);
        }
        drop((spaces, vectors, snaps, tx));
        *self.vectors.write().unwrap() = map;
        *self.load_report.lock().unwrap() = report;
        if rebuilt && self.opts.checkpoint_on_close {
            self.checkpoint()?;
        } else if !rebuilt {
            self.last_checkpoint.store(gen, Ordering::SeqCst);
        }
        Ok(())
    }

    /// Persist all vector indexes so the next open can skip rebuilding them.
    /// Cheap no-op if nothing changed since the last checkpoint. Called
    /// automatically on drop when `Options::checkpoint_on_close` is set.
    pub fn checkpoint(&self) -> Result<()> {
        // Holding the write lock means no commit is applying index changes,
        // so the in-memory indexes correspond exactly to `gen`.
        let tx = self.raw().begin_write()?;
        let gen = commit_gen(&tx.open_table(META)?)?;
        if self.last_checkpoint.load(Ordering::SeqCst) == gen {
            tx.abort()?;
            return Ok(());
        }
        {
            let spaces: Vec<(String, u32)> = tx
                .open_table(SPACES)?
                .iter()?
                .map(|r| {
                    let (k, v) = r?;
                    Ok((k.value().to_owned(), decode::<SpaceRecord>(v.value())?.id))
                })
                .collect::<Result<_>>()?;
            let map = self.vectors.read().unwrap();
            let mut snaps = tx.open_table(HNSW_SNAP)?;
            snaps.retain(|_, _| false)?;
            for (name, id) in spaces {
                if let Some(h) = map.get(&name) {
                    let bytes = h.serialize(gen);
                    for (i, chunk) in bytes.chunks(4 << 20).enumerate() {
                        snaps.insert((id, i as u32), chunk)?;
                    }
                }
            }
        }
        tx.commit()?;
        self.last_checkpoint.store(gen, Ordering::SeqCst);
        Ok(())
    }

    /// For each space: whether its index was loaded from a snapshot (`true`)
    /// or rebuilt (`false`) at open. Exposed for tests and diagnostics.
    #[doc(hidden)]
    pub fn index_load_report(&self) -> Vec<(String, bool)> {
        self.load_report.lock().unwrap().clone()
    }

    pub(crate) fn apply_vectors(&self, gen: u64, changes: &[VecChange]) -> Vec<VecUndo> {
        if changes.is_empty() {
            return Vec::new();
        }
        let mut map = self.vectors.write().unwrap();
        // Compact here — before recording undo info — so slot ids in the undo
        // log stay valid. All earlier transactions are committed by now.
        for h in map.values_mut() {
            if h.needs_compaction() {
                *h = h.compacted();
            }
        }
        let mut undo = Vec::with_capacity(changes.len());
        for c in changes {
            match c {
                VecChange::Space { name, dim, metric } => {
                    map.insert(name.clone(), Hnsw::new(*dim, *metric, self.opts_hnsw));
                    undo.push(VecUndo::Space(name.clone()));
                }
                VecChange::Upsert { space, node, v } => {
                    if let Some(h) = map.get_mut(space) {
                        undo.push(VecUndo::Index(space.clone(), h.insert(*node, v, gen)));
                    }
                }
                VecChange::Remove { space, node } => {
                    if let Some(u) = map.get_mut(space).and_then(|h| h.remove(*node, gen)) {
                        undo.push(VecUndo::Index(space.clone(), u));
                    }
                }
            }
        }
        undo
    }

    pub(crate) fn undo_vectors(&self, undo: Vec<VecUndo>) {
        if undo.is_empty() {
            return;
        }
        let mut map = self.vectors.write().unwrap();
        for u in undo.into_iter().rev() {
            match u {
                VecUndo::Space(name) => {
                    map.remove(&name);
                }
                VecUndo::Index(space, u) => {
                    if let Some(h) = map.get_mut(&space) {
                        h.undo(u);
                    }
                }
            }
        }
    }
}

fn space_rec(
    spaces: &impl ReadableTable<&'static str, &'static [u8]>,
    name: &str,
) -> Result<SpaceRecord> {
    let g = spaces
        .get(name)?
        .ok_or_else(|| Error::SpaceNotFound(name.to_owned()))?;
    decode(g.value())
}

/// Validate and (for cosine) normalise a vector for `rec`.
fn prepare(rec: &SpaceRecord, v: &[f32]) -> Result<Vec<f32>> {
    if v.len() != rec.dim as usize {
        return Err(Error::DimensionMismatch {
            expected: rec.dim as usize,
            got: v.len(),
        });
    }
    if v.iter().any(|x| !x.is_finite()) {
        return Err(Error::InvalidVector("contains NaN or infinity"));
    }
    let mut v = v.to_vec();
    if rec.metric == Metric::Cosine && !normalize(&mut v) {
        return Err(Error::InvalidVector("zero vector in a cosine space"));
    }
    Ok(v)
}

/// Read API shared by both transaction types.
macro_rules! vector_read_api {
    () => {
        /// The stored vector of `node` in `space` (normalised for cosine).
        pub fn get_vector(&self, node: NodeId, space: &str) -> Result<Option<Vec<f32>>> {
            let rec = space_rec(&self.tx.open_table(SPACES)?, space)?;
            Ok(self
                .tx
                .open_table(VECTORS)?
                .get((rec.id, node.0))?
                .map(|g| from_bytes(g.value())))
        }

        /// All vector spaces with their sizes.
        pub fn spaces(&self) -> Result<Vec<SpaceInfo>> {
            let vectors = self.tx.open_table(VECTORS)?;
            let mut out = Vec::new();
            for item in self.tx.open_table(SPACES)?.iter()? {
                let (name, rec) = item?;
                let rec: SpaceRecord = decode(rec.value())?;
                let len = vectors.range((rec.id, 0)..=(rec.id, u64::MAX))?.count() as u64;
                out.push(SpaceInfo {
                    name: name.value().to_owned(),
                    dim: rec.dim as usize,
                    metric: rec.metric,
                    len,
                });
            }
            Ok(out)
        }
    };
}

impl WriteTx<'_> {
    vector_read_api!();

    /// Declare a vector space. Idempotent if it already exists with the same
    /// `dim` and `metric`; errors if it exists with different ones.
    pub fn create_space(&self, name: &str, dim: usize, metric: Metric) -> Result<()> {
        if dim == 0 {
            return Err(Error::InvalidVector("dimension must be > 0"));
        }
        let spaces = self.tx.open_table(SPACES)?;
        if let Some(g) = spaces.get(name)? {
            let rec: SpaceRecord = decode(g.value())?;
            return if rec.dim as usize == dim && rec.metric == metric {
                Ok(())
            } else {
                Err(Error::SpaceConflict(name.to_owned()))
            };
        }
        drop(spaces);
        let id = self.next_id(META_NEXT_SPACE)? as u32;
        let rec = SpaceRecord {
            id,
            dim: dim as u32,
            metric,
        };
        self.tx
            .open_table(SPACES)?
            .insert(name, encode(&rec)?.as_slice())?;
        self.vec_changes.borrow_mut().push(VecChange::Space {
            name: name.to_owned(),
            dim,
            metric,
        });
        Ok(())
    }

    /// Set (or replace) the vector of `node` in `space`.
    pub fn set_vector(&self, node: NodeId, space: &str, v: &[f32]) -> Result<()> {
        if !self.node_exists(node)? {
            return Err(Error::NodeNotFound(node));
        }
        let rec = space_rec(&self.tx.open_table(SPACES)?, space)?;
        let v = prepare(&rec, v)?;
        self.tx
            .open_table(VECTORS)?
            .insert((rec.id, node.0), to_bytes(&v).as_slice())?;
        self.vec_changes.borrow_mut().push(VecChange::Upsert {
            space: space.to_owned(),
            node: node.0,
            v,
        });
        Ok(())
    }

    /// Remove the vector of `node` in `space`. Returns `false` if absent.
    pub fn remove_vector(&self, node: NodeId, space: &str) -> Result<bool> {
        let rec = space_rec(&self.tx.open_table(SPACES)?, space)?;
        let existed = self
            .tx
            .open_table(VECTORS)?
            .remove((rec.id, node.0))?
            .is_some();
        if existed {
            self.vec_changes.borrow_mut().push(VecChange::Remove {
                space: space.to_owned(),
                node: node.0,
            });
        }
        Ok(existed)
    }

    pub(crate) fn remove_all_vectors(&self, node: NodeId) -> Result<()> {
        let names: Vec<String> = self
            .tx
            .open_table(SPACES)?
            .iter()?
            .map(|r| r.map(|(k, _)| k.value().to_owned()))
            .collect::<std::result::Result<_, _>>()?;
        for name in names {
            self.remove_vector(node, &name)?;
        }
        Ok(())
    }
}

impl ReadTx<'_> {
    vector_read_api!();

    /// k nearest nodes to `q.vector` in `q.space` that match `q.filter`.
    pub fn search(&self, q: &SearchQuery) -> Result<Vec<Hit>> {
        Ok(self.search_inner(q)?.0)
    }

    fn search_inner(&self, q: &SearchQuery) -> Result<(Vec<Hit>, Vec<f32>, SpaceRecord)> {
        let rec = space_rec(&self.tx.open_table(SPACES)?, q.space)?;
        let qv = prepare(&rec, q.vector)?;
        let nodes = self.tx.open_table(NODES)?;
        let err: RefCell<Option<Error>> = RefCell::new(None);
        let mut cache: HashMap<u64, bool> = HashMap::new();
        let mut accept = |id: u64| -> bool {
            let Some(f) = &q.filter else { return true };
            *cache
                .entry(id)
                .or_insert_with(|| match read_node(&nodes, NodeId(id)) {
                    Ok(n) => n.is_some_and(|n| f.matches(&n)),
                    Err(e) => {
                        err.borrow_mut().get_or_insert(e);
                        false
                    }
                })
        };
        let ef = q.ef.unwrap_or(self.db.opts.ef_search).max(q.k);
        // Pre-filter when the filter is index-backed and selective enough that
        // an exact scan of the candidates beats filtered graph search
        // (cost ≈ c vs ≈ ef·2m·n/c → break-even c ≈ √(ef·2m·n); the 0.7 factor
        // is fitted in docs/plan/benchmark.md: an index entry + distance
        // costs ~0.19 µs, a filtered graph visit with a node decode ~2× more).
        let plan = match &q.filter {
            Some(f) => {
                let (n, sample) = {
                    let map = self.db.vectors.read().unwrap();
                    map.get(q.space)
                        .map_or((0, Vec::new()), |h| (h.slots(), h.sample(64, self.gen)))
                };
                let cap = (0.7 * ((ef * 2 * self.db.opts_hnsw.m * n) as f64).sqrt()) as usize;
                let cap = cap.max(self.db.opts.flat_search_threshold).max(q.k);
                self.plan_filter(f, cap, || {
                    let hits = sample.iter().filter(|&&id| accept(id)).count();
                    hits * n / sample.len().max(1)
                })?
            }
            None => None,
        };
        let raw = {
            let map = self.db.vectors.read().unwrap();
            let h = map
                .get(q.space)
                .ok_or_else(|| Error::Corrupt(format!("no index for space '{}'", q.space)))?;
            match plan {
                Some(p) => {
                    let exact = p.exact;
                    h.scan(&qv, &p.ids, q.k, self.gen, &mut |id| exact || accept(id))
                }
                None => h.search(&qv, q.k, ef, self.gen, &mut accept),
            }
        };
        if let Some(e) = err.into_inner() {
            return Err(e);
        }
        let hits = raw
            .into_iter()
            .map(|(id, d)| Hit {
                node: NodeId(id),
                distance: d,
                similarity: rec.metric.similarity(d),
            })
            .collect();
        Ok((hits, qv, rec))
    }

    /// Vector search for seeds, BFS expansion, then re-rank every candidate by
    /// `α·similarity + β·proximity + γ·node_weight` where
    /// - similarity: to the query vector (seed similarity for seeds),
    /// - proximity: `max(sim, 0)` for seeds, `edge_weight / (hops + 1)` otherwise,
    /// - node_weight: `degree / (degree + 8)`.
    ///
    /// The search filter is applied to expanded nodes too (traversal may pass
    /// through non-matching nodes, but they are never returned).
    pub fn hybrid_search(&self, q: &HybridQuery) -> Result<Vec<Scored>> {
        let (hits, qv, rec) = self.search_inner(&q.search)?;
        let seed_sim: HashMap<NodeId, f32> = hits.iter().map(|h| (h.node, h.similarity)).collect();
        let seeds: Vec<NodeId> = hits.iter().map(|h| h.node).collect();
        let visits: Vec<Visit> = self.bfs(&seeds, &q.expand)?;

        let nodes = self.tx.open_table(NODES)?;
        let vectors = self.tx.open_table(VECTORS)?;
        let mut kept: Vec<(Visit, f32)> = Vec::with_capacity(visits.len());
        for v in visits {
            let sim = match seed_sim.get(&v.node) {
                Some(&s) => s,
                None => {
                    if let Some(f) = &q.search.filter {
                        match read_node(&nodes, v.node)? {
                            Some(n) if f.matches(&n) => {}
                            _ => continue,
                        }
                    }
                    match vectors.get((rec.id, v.node.0))? {
                        Some(g) => rec
                            .metric
                            .similarity(rec.metric.distance(&qv, &from_bytes(g.value()))),
                        None => 0.0,
                    }
                }
            };
            kept.push((v, sim));
        }

        let degrees: Vec<usize> = self.with_adjacency(|adj| {
            kept.iter()
                .map(|(v, _)| {
                    let mut d = 0;
                    adj.for_each(v.node.0, Direction::Both, &mut |_| d += 1)?;
                    Ok(d)
                })
                .collect()
        })?;

        let w = q.scoring;
        let mut out: Vec<Scored> = kept
            .into_iter()
            .zip(degrees)
            .map(|((v, sim), deg)| {
                let is_seed = v.hops == 0;
                let proximity = if is_seed {
                    sim.max(0.0)
                } else {
                    v.weight / (v.hops as f32 + 1.0)
                };
                let s = w.alpha * sim + w.beta * proximity + w.gamma * node_weight(deg);
                Scored {
                    node: v.node,
                    score: if s.is_finite() { s } else { 0.0 },
                    similarity: sim,
                    hops: v.hops,
                    via: v.via,
                    is_seed,
                }
            })
            .collect();
        out.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.node.cmp(&b.node)));
        out.truncate(q.limit);
        Ok(out)
    }
}

impl LinkDb {
    fn db_read(&self) -> Result<redb::ReadTransaction> {
        Ok(self.raw().begin_read()?)
    }
}
