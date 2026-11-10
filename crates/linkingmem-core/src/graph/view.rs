//! In-memory graph view: immutable CSR snapshot + mutable delta overlay.
//!
//! Writes never touch the CSR. Each commit produces a new `GraphView` whose
//! delta records added edges, removed edge ids and weight overrides. Once the
//! delta grows past a threshold it is folded into a fresh CSR ("merge").
//! Views are shared via `Arc`, so readers holding an old view are unaffected.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::{AdjEntry, Adjacency, Change};
use crate::error::Result;
use crate::model::Direction;

#[derive(Debug, Default, Clone)]
pub(crate) struct Interner {
    names: Vec<Arc<str>>,
    ids: HashMap<Arc<str>, u32>,
}

impl Interner {
    pub fn intern(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.ids.get(s) {
            return id;
        }
        let id = self.names.len() as u32;
        let name: Arc<str> = Arc::from(s);
        self.names.push(name.clone());
        self.ids.insert(name, id);
        id
    }
    pub fn name(&self, id: u32) -> &str {
        &self.names[id as usize]
    }
}

/// Edge as stored in the view: one per direction.
#[derive(Debug, Clone, Copy)]
struct Packed {
    edge: u64,
    other: u64,
    label: u32,
    weight: f32,
}

/// One edge in source form, used to (re)build a CSR.
#[derive(Debug, Clone, Copy)]
pub(crate) struct EdgeRow {
    pub id: u64,
    pub from: u64,
    pub to: u64,
    pub label: u32,
    pub weight: f32,
}

#[derive(Debug, Default)]
struct Half {
    offsets: Vec<u32>,
    entries: Vec<Packed>,
}

impl Half {
    fn build(n: usize, rows: &[EdgeRow], src: impl Fn(&EdgeRow) -> (usize, u64)) -> Self {
        let mut offsets = vec![0u32; n + 1];
        for r in rows {
            offsets[src(r).0 + 1] += 1;
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        let mut cursor = offsets.clone();
        let placeholder = Packed {
            edge: 0,
            other: 0,
            label: 0,
            weight: 0.0,
        };
        let mut entries = vec![placeholder; rows.len()];
        // rows are sorted by edge id → each node's slice stays sorted too
        for r in rows {
            let (i, other) = src(r);
            entries[cursor[i] as usize] = Packed {
                edge: r.id,
                other,
                label: r.label,
                weight: r.weight,
            };
            cursor[i] += 1;
        }
        Self { offsets, entries }
    }

    fn slice(&self, i: u32) -> &[Packed] {
        let i = i as usize;
        &self.entries[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }
}

/// Compressed sparse row adjacency over the nodes that have at least one edge.
#[derive(Debug, Default)]
struct Csr {
    index: HashMap<u64, u32>,
    ids: Vec<u64>,
    out: Half,
    inn: Half,
}

impl Csr {
    fn build(mut rows: Vec<EdgeRow>) -> Self {
        rows.sort_unstable_by_key(|r| r.id);
        let mut ids: Vec<u64> = rows.iter().flat_map(|r| [r.from, r.to]).collect();
        ids.sort_unstable();
        ids.dedup();
        let index: HashMap<u64, u32> = ids
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, i as u32))
            .collect();
        let n = ids.len();
        let out = Half::build(n, &rows, |r| (index[&r.from] as usize, r.to));
        let inn = Half::build(n, &rows, |r| (index[&r.to] as usize, r.from));
        Self {
            index,
            ids,
            out,
            inn,
        }
    }

    fn edge_count(&self) -> usize {
        self.out.entries.len()
    }
}

#[derive(Debug, Default, Clone)]
struct Delta {
    out_add: HashMap<u64, Vec<Packed>>,
    in_add: HashMap<u64, Vec<Packed>>,
    /// CSR edges deleted since the last merge.
    removed: HashSet<u64>,
    /// Weight overrides for CSR edges.
    weights: HashMap<u64, f32>,
    ops: usize,
}

impl Delta {
    fn update_added(&mut self, id: u64, from: u64, to: u64, f: impl Fn(&mut Vec<Packed>)) -> bool {
        let hit = self
            .out_add
            .get(&from)
            .is_some_and(|v| v.iter().any(|p| p.edge == id));
        if hit {
            for (map, key) in [(&mut self.out_add, from), (&mut self.in_add, to)] {
                if let Some(v) = map.get_mut(&key) {
                    f(v);
                    if v.is_empty() {
                        map.remove(&key);
                    }
                }
            }
        }
        hit
    }
}

#[derive(Debug, Clone)]
pub(crate) struct GraphView {
    /// Database graph generation this view reflects.
    pub gen: u64,
    csr: Arc<Csr>,
    labels: Arc<Interner>,
    delta: Arc<Delta>,
}

impl GraphView {
    /// Build a view from edges given as `(id, from, to, label, weight)`.
    pub fn build<'a>(
        gen: u64,
        edges: impl IntoIterator<Item = (u64, u64, u64, &'a str, f32)>,
    ) -> Self {
        let mut labels = Interner::default();
        let rows = edges
            .into_iter()
            .map(|(id, from, to, label, weight)| EdgeRow {
                id,
                from,
                to,
                label: labels.intern(label),
                weight,
            })
            .collect();
        Self {
            gen,
            csr: Arc::new(Csr::build(rows)),
            labels: Arc::new(labels),
            delta: Arc::default(),
        }
    }

    /// Number of edge mutations accumulated since the last merge.
    pub fn delta_ops(&self) -> usize {
        self.delta.ops
    }

    pub fn csr_edges(&self) -> usize {
        self.csr.edge_count()
    }

    /// Return a new view with `changes` applied, tagged with `gen`.
    pub fn apply(&self, gen: u64, changes: &[Change]) -> Self {
        let mut labels = self.labels.clone();
        let mut delta = self.delta.clone();
        let d = Arc::make_mut(&mut delta);
        for c in changes {
            d.ops += 1;
            match c {
                Change::Added {
                    id,
                    from,
                    to,
                    label,
                    weight,
                } => {
                    let label = Arc::make_mut(&mut labels).intern(label);
                    let p = |other| Packed {
                        edge: *id,
                        other,
                        label,
                        weight: *weight,
                    };
                    d.out_add.entry(*from).or_default().push(p(*to));
                    d.in_add.entry(*to).or_default().push(p(*from));
                }
                Change::Removed { id, from, to } => {
                    let id = *id;
                    if !d.update_added(id, *from, *to, |v| v.retain(|p| p.edge != id)) {
                        d.removed.insert(id);
                        d.weights.remove(&id);
                    }
                }
                Change::Weight {
                    id,
                    from,
                    to,
                    weight,
                } => {
                    let (id, w) = (*id, *weight);
                    let updated = d.update_added(id, *from, *to, |v| {
                        for p in v.iter_mut().filter(|p| p.edge == id) {
                            p.weight = w;
                        }
                    });
                    if !updated {
                        d.weights.insert(id, w);
                    }
                }
            }
        }
        Self {
            gen,
            csr: self.csr.clone(),
            labels,
            delta,
        }
    }

    /// Fold the delta into a fresh CSR.
    pub fn merged(&self) -> Self {
        let d = &self.delta;
        let mut rows = Vec::with_capacity(self.csr.edge_count() + d.ops);
        for (i, &from) in self.csr.ids.iter().enumerate() {
            for p in self.csr.out.slice(i as u32) {
                if !d.removed.contains(&p.edge) {
                    rows.push(EdgeRow {
                        id: p.edge,
                        from,
                        to: p.other,
                        label: p.label,
                        weight: d.weights.get(&p.edge).copied().unwrap_or(p.weight),
                    });
                }
            }
        }
        for (&from, v) in &d.out_add {
            rows.extend(v.iter().map(|p| EdgeRow {
                id: p.edge,
                from,
                to: p.other,
                label: p.label,
                weight: p.weight,
            }));
        }
        Self {
            gen: self.gen,
            csr: Arc::new(Csr::build(rows)),
            labels: self.labels.clone(),
            delta: Arc::default(),
        }
    }

    fn visit_half(
        &self,
        half: &Half,
        add: &HashMap<u64, Vec<Packed>>,
        node: u64,
        skip_self: bool,
        f: &mut dyn FnMut(AdjEntry<'_>),
    ) {
        let d = &self.delta;
        let mut emit = |p: &Packed, w: f32| {
            if !(skip_self && p.other == node) {
                f(AdjEntry {
                    edge: p.edge,
                    other: p.other,
                    label: self.labels.name(p.label),
                    weight: w,
                });
            }
        };
        if let Some(&i) = self.csr.index.get(&node) {
            for p in half.slice(i) {
                if !d.removed.contains(&p.edge) {
                    emit(p, d.weights.get(&p.edge).copied().unwrap_or(p.weight));
                }
            }
        }
        // delta edges are always newer than CSR edges → order stays ascending
        if let Some(v) = add.get(&node) {
            for p in v {
                emit(p, p.weight);
            }
        }
    }
}

impl Adjacency for GraphView {
    fn for_each(&self, node: u64, dir: Direction, f: &mut dyn FnMut(AdjEntry<'_>)) -> Result<()> {
        let d = &self.delta;
        match dir {
            Direction::Out => self.visit_half(&self.csr.out, &d.out_add, node, false, f),
            Direction::In => self.visit_half(&self.csr.inn, &d.in_add, node, false, f),
            Direction::Both => {
                self.visit_half(&self.csr.out, &d.out_add, node, false, f);
                self.visit_half(&self.csr.inn, &d.in_add, node, true, f);
            }
        }
        Ok(())
    }
}
