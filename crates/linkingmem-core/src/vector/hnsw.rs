//! Mutable HNSW index (Malkov & Yashunin, 2016) with MVCC-style visibility.
//!
//! Every slot carries `[ins_gen, del_gen)`: a reader at commit generation `g`
//! sees the slot iff `ins_gen <= g < del_gen`. Updates append a new slot and
//! retire the old one, deletes only retire. Retired slots stay in the graph as
//! navigation waypoints until the index is compacted (rebuilt from live slots).

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};

use super::Metric;

pub(crate) const LIVE: u64 = u64::MAX;
const NONE: u32 = u32::MAX;

#[derive(Debug, Clone, Copy)]
pub(crate) struct HnswParams {
    /// Max links per node on upper layers (layer 0 gets 2·m).
    pub m: usize,
    pub ef_construction: usize,
    /// Below this many slots, search is exact brute force.
    pub flat_threshold: usize,
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct Cand {
    d: f32,
    s: u32,
}
impl Eq for Cand {}
impl Ord for Cand {
    fn cmp(&self, o: &Self) -> Ordering {
        self.d.total_cmp(&o.d).then(self.s.cmp(&o.s))
    }
}
impl PartialOrd for Cand {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct OrdF32(f32);
impl Eq for OrdF32 {}
impl Ord for OrdF32 {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.total_cmp(&o.0)
    }
}
impl PartialOrd for OrdF32 {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

struct Visited(Vec<u64>);
impl Visited {
    fn new(n: usize) -> Self {
        Self(vec![0; n.div_ceil(64)])
    }
    /// Mark `i`; returns true if it was not yet marked.
    #[inline]
    fn insert(&mut self, i: u32) -> bool {
        let (w, b) = ((i / 64) as usize, 1u64 << (i % 64));
        let fresh = self.0[w] & b == 0;
        self.0[w] |= b;
        fresh
    }
}

pub(crate) struct Hnsw {
    pub dim: usize,
    pub metric: Metric,
    p: HnswParams,
    ml: f64,
    data: Vec<f32>,
    ext: Vec<u64>,
    ins_gen: Vec<u64>,
    del_gen: Vec<u64>,
    /// slot → layer → neighbour slots
    links: Vec<Vec<Vec<u32>>>,
    /// external id → newest slot (kept after delete so old snapshots can
    /// still walk the version chain)
    latest: HashMap<u64, u32>,
    /// slot → previous version of the same external id (`NONE` if first)
    prev: Vec<u32>,
    entry: Option<u32>,
    max_level: usize,
    rng: u64,
    dead: usize,
}

/// Information needed to roll back an `insert` / `remove`.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Undo {
    Insert {
        slot: u32,
        prev: Option<u32>,
        retired_prev: bool,
    },
    Remove {
        slot: u32,
    },
}

impl Hnsw {
    pub fn new(dim: usize, metric: Metric, p: HnswParams) -> Self {
        Self {
            dim,
            metric,
            p,
            ml: 1.0 / (p.m.max(2) as f64).ln(),
            data: Vec::new(),
            ext: Vec::new(),
            ins_gen: Vec::new(),
            del_gen: Vec::new(),
            links: Vec::new(),
            latest: HashMap::new(),
            prev: Vec::new(),
            entry: None,
            max_level: 0,
            rng: 0x2545_F491_4F6C_DD1D,
            dead: 0,
        }
    }

    #[inline]
    fn vec(&self, s: u32) -> &[f32] {
        let i = s as usize * self.dim;
        &self.data[i..i + self.dim]
    }

    #[inline]
    fn dist(&self, q: &[f32], s: u32) -> f32 {
        self.metric.distance(q, self.vec(s))
    }

    #[inline]
    fn visible(&self, s: u32, gen: u64) -> bool {
        let s = s as usize;
        self.ins_gen[s] <= gen && gen < self.del_gen[s]
    }

    pub fn slots(&self) -> usize {
        self.ext.len()
    }

    fn random_level(&mut self) -> usize {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        let u = ((self.rng >> 11) as f64 + 1.0) / (1u64 << 53) as f64; // (0, 1]
        ((-u.ln()) * self.ml).floor().min(16.0) as usize
    }

    // ── mutation ─────────────────────────────────────────────────────────────

    /// Insert (or replace) the vector of `ext`, visible from generation `gen`.
    /// `v` must already be normalised for cosine spaces.
    pub fn insert(&mut self, ext: u64, v: &[f32], gen: u64) -> Undo {
        debug_assert_eq!(v.len(), self.dim);
        let level = self.random_level();
        let slot = self.ext.len() as u32;
        self.data.extend_from_slice(v);
        self.ext.push(ext);
        self.ins_gen.push(gen);
        self.del_gen.push(LIVE);
        self.links.push(vec![Vec::new(); level + 1]);
        let prev = self.latest.insert(ext, slot);
        self.prev.push(prev.unwrap_or(NONE));
        let mut retired_prev = false;
        if let Some(p) = prev {
            if self.del_gen[p as usize] == LIVE {
                self.del_gen[p as usize] = gen;
                self.dead += 1;
                retired_prev = true;
            }
        }
        let undo = Undo::Insert {
            slot,
            prev,
            retired_prev,
        };

        let Some(mut ep) = self.entry else {
            self.entry = Some(slot);
            self.max_level = level;
            return undo;
        };
        let q = v.to_vec();
        for lc in (level + 1..=self.max_level).rev() {
            ep = self.greedy(&q, ep, lc);
        }
        for lc in (0..=level.min(self.max_level)).rev() {
            let w = self.search_layer(&q, &[ep], self.p.ef_construction, lc, &mut |_| true);
            let nbrs = self.select(&w, self.p.m);
            let cap = if lc == 0 { self.p.m * 2 } else { self.p.m };
            for &n in &nbrs {
                self.links[n as usize][lc].push(slot);
                if self.links[n as usize][lc].len() > cap {
                    self.shrink(n, lc, cap);
                }
            }
            self.links[slot as usize][lc] = nbrs;
            ep = w[0].s;
        }
        if level > self.max_level {
            self.entry = Some(slot);
            self.max_level = level;
        }
        undo
    }

    /// Retire the current vector of `ext` at generation `gen`.
    pub fn remove(&mut self, ext: u64, gen: u64) -> Option<Undo> {
        let slot = *self.latest.get(&ext)?;
        if self.del_gen[slot as usize] != LIVE {
            return None;
        }
        self.del_gen[slot as usize] = gen;
        self.dead += 1;
        Some(Undo::Remove { slot })
    }

    pub fn undo(&mut self, u: Undo) {
        match u {
            Undo::Insert {
                slot,
                prev,
                retired_prev,
            } => {
                let s = slot as usize;
                self.del_gen[s] = self.ins_gen[s]; // never visible
                self.dead += 1;
                let ext = self.ext[s];
                match prev {
                    Some(p) => {
                        self.latest.insert(ext, p);
                        if retired_prev {
                            self.del_gen[p as usize] = LIVE;
                            self.dead -= 1;
                        }
                    }
                    None => {
                        self.latest.remove(&ext);
                    }
                }
            }
            Undo::Remove { slot } => {
                self.del_gen[slot as usize] = LIVE;
                self.dead -= 1;
            }
        }
    }

    pub fn needs_compaction(&self) -> bool {
        self.dead > 1000.max(self.slots() / 4)
    }

    /// Rebuild from live slots only. Readers older than a retired slot's
    /// `del_gen` will no longer see it — acceptable for long-lived snapshots.
    pub fn compacted(&self) -> Self {
        let mut h = Hnsw::new(self.dim, self.metric, self.p);
        for s in 0..self.slots() as u32 {
            if self.del_gen[s as usize] == LIVE {
                h.insert(self.ext[s as usize], self.vec(s), self.ins_gen[s as usize]);
            }
        }
        h
    }

    /// The vector of `ext` as seen by a reader at `gen`, if any.
    pub fn get_visible(&self, ext: u64, gen: u64) -> Option<&[f32]> {
        let mut s = *self.latest.get(&ext)?;
        loop {
            if self.visible(s, gen) {
                return Some(self.vec(s));
            }
            s = self.prev[s as usize];
            if s == NONE {
                return None;
            }
        }
    }

    /// Up to `n` evenly spaced external ids visible at `gen` (for selectivity
    /// estimation).
    pub fn sample(&self, n: usize, gen: u64) -> Vec<u64> {
        let step = (self.slots() / n.max(1)).max(1);
        (0..self.slots() as u32)
            .step_by(step)
            .filter(|&s| self.visible(s, gen))
            .map(|s| self.ext[s as usize])
            .take(n)
            .collect()
    }

    /// Exact top-k over an explicit candidate set (pre-filtered search).
    pub fn scan(
        &self,
        q: &[f32],
        candidates: &[u64],
        k: usize,
        gen: u64,
        accept: &mut dyn FnMut(u64) -> bool,
    ) -> Vec<(u64, f32)> {
        let mut heap: BinaryHeap<(OrdF32, u64)> = BinaryHeap::with_capacity(k + 1);
        if k == 0 {
            return Vec::new();
        }
        for &id in candidates {
            let Some(v) = self.get_visible(id, gen) else {
                continue;
            };
            let d = OrdF32(self.metric.distance(q, v));
            if heap.len() == k && d >= heap.peek().unwrap().0 {
                continue;
            }
            if !accept(id) {
                continue;
            }
            heap.push((d, id));
            if heap.len() > k {
                heap.pop();
            }
        }
        heap.into_sorted_vec()
            .into_iter()
            .map(|(d, id)| (id, d.0))
            .collect()
    }

    // ── search ───────────────────────────────────────────────────────────────

    fn greedy(&self, q: &[f32], mut ep: u32, lc: usize) -> u32 {
        let mut best = self.dist(q, ep);
        loop {
            let mut changed = false;
            for &n in &self.links[ep as usize][lc] {
                let d = self.dist(q, n);
                if d < best {
                    best = d;
                    ep = n;
                    changed = true;
                }
            }
            if !changed {
                return ep;
            }
        }
    }

    /// Beam search on one layer. Every reachable node is used for navigation;
    /// only nodes passing `accept` enter the result set. Sorted ascending.
    fn search_layer(
        &self,
        q: &[f32],
        eps: &[u32],
        ef: usize,
        lc: usize,
        accept: &mut dyn FnMut(u32) -> bool,
    ) -> Vec<Cand> {
        let mut visited = Visited::new(self.slots());
        let mut cands: BinaryHeap<Reverse<Cand>> = BinaryHeap::new();
        let mut res: BinaryHeap<Cand> = BinaryHeap::new();
        for &e in eps {
            visited.insert(e);
            let c = Cand {
                d: self.dist(q, e),
                s: e,
            };
            cands.push(Reverse(c));
            if accept(e) {
                res.push(c);
            }
        }
        while let Some(Reverse(c)) = cands.pop() {
            if res.len() >= ef && c.d > res.peek().map_or(f32::INFINITY, |w| w.d) {
                break;
            }
            for &n in &self.links[c.s as usize][lc] {
                if !visited.insert(n) {
                    continue;
                }
                let d = self.dist(q, n);
                let worst = res.peek().map_or(f32::INFINITY, |w| w.d);
                if res.len() < ef || d < worst {
                    let nc = Cand { d, s: n };
                    cands.push(Reverse(nc));
                    if accept(n) {
                        res.push(nc);
                        if res.len() > ef {
                            res.pop();
                        }
                    }
                }
            }
        }
        res.into_sorted_vec()
    }

    /// Neighbour-selection heuristic (keeps diverse links), padded with the
    /// closest pruned candidates to preserve connectivity.
    fn select(&self, sorted: &[Cand], m: usize) -> Vec<u32> {
        let mut keep: Vec<u32> = Vec::with_capacity(m);
        let mut pruned: Vec<u32> = Vec::new();
        for c in sorted {
            if keep.len() >= m {
                break;
            }
            let diverse = keep
                .iter()
                .all(|&r| self.metric.distance(self.vec(c.s), self.vec(r)) > c.d);
            if diverse {
                keep.push(c.s);
            } else {
                pruned.push(c.s);
            }
        }
        for s in pruned {
            if keep.len() >= m {
                break;
            }
            keep.push(s);
        }
        keep
    }

    fn shrink(&mut self, n: u32, lc: usize, cap: usize) {
        let base = self.vec(n).to_vec();
        let mut cands: Vec<Cand> = self.links[n as usize][lc]
            .iter()
            .map(|&s| Cand {
                d: self.dist(&base, s),
                s,
            })
            .collect();
        cands.sort_unstable();
        self.links[n as usize][lc] = self.select(&cands, cap);
    }

    fn brute(&self, q: &[f32], k: usize, ok: &mut dyn FnMut(u32) -> bool) -> Vec<Cand> {
        let mut heap: BinaryHeap<Cand> = BinaryHeap::with_capacity(k + 1);
        for s in 0..self.slots() as u32 {
            if !ok(s) {
                continue;
            }
            let c = Cand {
                d: self.dist(q, s),
                s,
            };
            if heap.len() < k {
                heap.push(c);
            } else if c < *heap.peek().unwrap() {
                heap.pop();
                heap.push(c);
            }
        }
        heap.into_sorted_vec()
    }

    /// k nearest visible vectors at `gen` that pass `accept(ext_id)`.
    /// Falls back to exact search for small indexes or when the filtered
    /// graph search cannot fill `k` results.
    pub fn search(
        &self,
        q: &[f32],
        k: usize,
        ef: usize,
        gen: u64,
        accept: &mut dyn FnMut(u64) -> bool,
    ) -> Vec<(u64, f32)> {
        let Some(mut ep) = self.entry else {
            return Vec::new();
        };
        if k == 0 {
            return Vec::new();
        }
        let mut ok = |s: u32| self.visible(s, gen) && accept(self.ext[s as usize]);
        let res = if self.slots() <= self.p.flat_threshold {
            self.brute(q, k, &mut ok)
        } else {
            for lc in (1..=self.max_level).rev() {
                ep = self.greedy(q, ep, lc);
            }
            let mut r = self.search_layer(q, &[ep], ef.max(k), 0, &mut ok);
            if r.len() < k {
                r = self.brute(q, k, &mut ok);
            }
            r.truncate(k);
            r
        };
        res.into_iter()
            .map(|c| (self.ext[c.s as usize], c.d))
            .collect()
    }
}

// ── persistence ──────────────────────────────────────────────────────────────

const MAGIC: &[u8; 4] = b"LMH1";

pub(crate) fn fnv64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn metric_tag(m: Metric) -> u8 {
    match m {
        Metric::Cosine => 0,
        Metric::Dot => 1,
        Metric::L2 => 2,
    }
}

struct Cursor<'a>(&'a [u8]);
impl Cursor<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        if self.0.len() < n {
            return None;
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Some(a)
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
}

impl Hnsw {
    /// Serialise the graph as of commit generation `gen`. Live slots store a
    /// hash of their vector (the vector itself lives in the `vectors` table);
    /// retired slots store the vector inline because navigation still needs it.
    pub fn serialize(&self, gen: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.slots() * (32 + self.p.m * 12));
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&gen.to_le_bytes());
        out.extend_from_slice(&(self.dim as u32).to_le_bytes());
        out.push(metric_tag(self.metric));
        out.extend_from_slice(&(self.p.m as u32).to_le_bytes());
        out.extend_from_slice(&self.entry.unwrap_or(NONE).to_le_bytes());
        out.extend_from_slice(&(self.max_level as u32).to_le_bytes());
        out.extend_from_slice(&self.rng.to_le_bytes());
        out.extend_from_slice(&(self.slots() as u64).to_le_bytes());
        for s in 0..self.slots() as u32 {
            let i = s as usize;
            let live = self.del_gen[i] == LIVE;
            out.extend_from_slice(&self.ext[i].to_le_bytes());
            out.push(live as u8);
            out.push(self.links[i].len() as u8);
            if live {
                out.extend_from_slice(&fnv64(&super::to_bytes(self.vec(s))).to_le_bytes());
            } else {
                out.extend_from_slice(&super::to_bytes(self.vec(s)));
            }
            for layer in &self.links[i] {
                out.extend_from_slice(&(layer.len() as u32).to_le_bytes());
                for &n in layer {
                    out.extend_from_slice(&n.to_le_bytes());
                }
            }
        }
        out
    }

    /// Restore a graph saved by [`serialize`]. Returns `None` — caller must
    /// rebuild — unless the snapshot is for `gen`, matches `dim`/`metric`/`m`,
    /// and `live_vectors` contains exactly the snapshot's live vectors.
    pub fn deserialize(
        bytes: &[u8],
        dim: usize,
        metric: Metric,
        p: HnswParams,
        gen: u64,
        live_vectors: impl Iterator<Item = (u64, Vec<f32>)>,
    ) -> Option<Self> {
        let mut c = Cursor(bytes);
        if c.take(4)? != MAGIC || c.u64()? != gen {
            return None;
        }
        if c.u32()? as usize != dim || c.u8()? != metric_tag(metric) || c.u32()? as usize != p.m {
            return None;
        }
        let entry = c.u32()?;
        let max_level = c.u32()? as usize;
        let rng = c.u64()?;
        let n = c.u64()? as usize;

        let mut h = Hnsw::new(dim, metric, p);
        h.entry = (entry != NONE).then_some(entry);
        h.max_level = max_level;
        h.rng = rng;
        h.data = vec![0.0; n * dim];
        let mut hashes: HashMap<u64, (u32, u64)> = HashMap::new();
        for s in 0..n as u32 {
            let ext = c.u64()?;
            let live = c.u8()? == 1;
            let levels = c.u8()? as usize;
            if live {
                hashes.insert(ext, (s, c.u64()?));
                h.latest.insert(ext, s);
                h.del_gen.push(LIVE);
            } else {
                let v = super::from_bytes(c.take(dim * 4)?);
                let i = s as usize * dim;
                h.data[i..i + dim].copy_from_slice(&v);
                h.del_gen.push(0);
                h.dead += 1;
            }
            h.ext.push(ext);
            h.ins_gen.push(0);
            h.prev.push(NONE);
            let mut ls = Vec::with_capacity(levels);
            for _ in 0..levels {
                let len = c.u32()? as usize;
                let mut layer = Vec::with_capacity(len);
                for _ in 0..len {
                    let nb = c.u32()?;
                    if nb as usize >= n {
                        return None;
                    }
                    layer.push(nb);
                }
                ls.push(layer);
            }
            h.links.push(ls);
        }
        if !c.0.is_empty() || entry != NONE && entry as usize >= n {
            return None;
        }
        let mut filled = 0;
        for (ext, v) in live_vectors {
            let (s, hash) = hashes.get(&ext).copied()?;
            if v.len() != dim || fnv64(&super::to_bytes(&v)) != hash {
                return None;
            }
            let i = s as usize * dim;
            h.data[i..i + dim].copy_from_slice(&v);
            filled += 1;
        }
        (filled == hashes.len()).then_some(h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(flat: usize) -> HnswParams {
        HnswParams {
            m: 16,
            ef_construction: 100,
            flat_threshold: flat,
        }
    }

    fn data(n: usize, dim: usize) -> Vec<Vec<f32>> {
        let mut x: u64 = 88172645463325252;
        (0..n)
            .map(|_| {
                (0..dim)
                    .map(|_| {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        (x % 10_000) as f32 / 10_000.0
                    })
                    .collect()
            })
            .collect()
    }

    fn exact(vs: &[Vec<f32>], q: &[f32], k: usize, live: impl Fn(usize) -> bool) -> Vec<u64> {
        let mut d: Vec<(f32, u64)> = vs
            .iter()
            .enumerate()
            .filter(|(i, _)| live(*i))
            .map(|(i, v)| (Metric::L2.distance(q, v), i as u64))
            .collect();
        d.sort_by(|a, b| a.0.total_cmp(&b.0));
        d.into_iter().take(k).map(|x| x.1).collect()
    }

    fn recall(got: &[(u64, f32)], truth: &[u64]) -> f32 {
        let hit = got.iter().filter(|(id, _)| truth.contains(id)).count();
        hit as f32 / truth.len() as f32
    }

    #[test]
    fn high_recall_on_random_data() {
        let vs = data(3000, 16);
        let mut h = Hnsw::new(16, Metric::L2, params(0));
        for (i, v) in vs.iter().enumerate() {
            h.insert(i as u64, v, 0);
        }
        let qs = data(50, 16);
        let r: f32 = qs
            .iter()
            .map(|q| {
                recall(
                    &h.search(q, 10, 64, 0, &mut |_| true),
                    &exact(&vs, q, 10, |_| true),
                )
            })
            .sum::<f32>()
            / qs.len() as f32;
        assert!(r > 0.95, "recall {r}");
    }

    #[test]
    fn visibility_by_generation_and_undo() {
        let mut h = Hnsw::new(2, Metric::L2, params(0));
        h.insert(1, &[0.0, 0.0], 1);
        h.insert(2, &[1.0, 1.0], 2);
        let ids = |h: &Hnsw, g| {
            let mut v: Vec<u64> = h
                .search(&[0.0, 0.0], 10, 10, g, &mut |_| true)
                .iter()
                .map(|x| x.0)
                .collect();
            v.sort();
            v
        };
        assert_eq!(ids(&h, 0), Vec::<u64>::new());
        assert_eq!(ids(&h, 1), vec![1]);
        assert_eq!(ids(&h, 2), vec![1, 2]);

        // replace 1 at gen 3: old readers see old vector, new readers the new one
        h.insert(1, &[5.0, 5.0], 3);
        let d1 = |h: &Hnsw, g| {
            h.search(&[0.0, 0.0], 10, 10, g, &mut |_| true)
                .into_iter()
                .find(|x| x.0 == 1)
                .map(|x| x.1)
        };
        assert_eq!(d1(&h, 2), Some(0.0));
        assert_eq!(d1(&h, 3), Some(50.0));

        let u = h.remove(2, 4).unwrap();
        assert_eq!(ids(&h, 4), vec![1]);
        assert_eq!(ids(&h, 3), vec![1, 2]);
        h.undo(u);
        assert_eq!(ids(&h, 4), vec![1, 2]);

        let u = h.insert(9, &[0.1, 0.1], 5);
        h.undo(u);
        assert_eq!(ids(&h, 5), vec![1, 2]);
    }

    #[test]
    fn filtered_search_and_deletes_with_compaction() {
        let vs = data(4000, 8);
        let mut h = Hnsw::new(8, Metric::L2, params(0));
        for (i, v) in vs.iter().enumerate() {
            h.insert(i as u64, v, 0);
        }
        // delete 40% → triggers compaction threshold
        for i in (0..4000).filter(|i| i % 5 < 2) {
            h.remove(i as u64, 1);
        }
        assert!(h.needs_compaction());
        let h2 = h.compacted();
        assert_eq!(h2.slots(), 2400);
        let live = |i: usize| i % 5 >= 2;
        for hh in [&h, &h2] {
            let q = &data(1, 8)[0];
            let got = hh.search(q, 10, 64, 1, &mut |_| true);
            assert!(got.iter().all(|(id, _)| live(*id as usize)));
            assert!(recall(&got, &exact(&vs, q, 10, live)) >= 0.9);
            // 1%-selective filter: results must all pass and stay accurate
            let f = |id: u64| id % 100 == 7;
            let got = hh.search(q, 5, 64, 1, &mut |id| f(id));
            assert_eq!(got.len(), 5);
            assert!(got.iter().all(|(id, _)| f(*id) && live(*id as usize)));
            assert!(recall(&got, &exact(&vs, q, 5, |i| live(i) && f(i as u64))) >= 0.8);
        }
    }

    #[test]
    fn version_chain_serves_old_snapshots() {
        let mut h = Hnsw::new(2, Metric::L2, params(0));
        h.insert(1, &[0.0, 0.0], 1);
        h.insert(1, &[1.0, 1.0], 2);
        h.remove(1, 3);
        assert_eq!(h.get_visible(1, 0), None);
        assert_eq!(h.get_visible(1, 1), Some(&[0.0, 0.0][..]));
        assert_eq!(h.get_visible(1, 2), Some(&[1.0, 1.0][..]));
        assert_eq!(h.get_visible(1, 3), None);
        assert!(h.remove(1, 4).is_none(), "already removed");
        let got = h.scan(&[0.0, 0.0], &[1, 99], 5, 1, &mut |_| true);
        assert_eq!(got, vec![(1, 0.0)]);
    }

    #[test]
    fn serialize_roundtrip_including_retired_slots() {
        let vs = data(500, 8);
        let mut h = Hnsw::new(8, Metric::L2, params(0));
        for (i, v) in vs.iter().enumerate() {
            h.insert(i as u64, v, 0);
        }
        for i in (0..500).step_by(3) {
            h.remove(i as u64, 1);
        }
        let bytes = h.serialize(7);
        let live = || {
            (0..500)
                .filter(|i| i % 3 != 0)
                .map(|i| (i as u64, vs[i].clone()))
        };
        let g = Hnsw::deserialize(&bytes, 8, Metric::L2, params(0), 7, live()).unwrap();
        let q = &data(1, 8)[0];
        assert_eq!(
            g.search(q, 10, 64, 9, &mut |_| true),
            h.search(q, 10, 64, 9, &mut |_| true)
        );

        // wrong gen, missing vector, or changed vector → None
        assert!(Hnsw::deserialize(&bytes, 8, Metric::L2, params(0), 8, live()).is_none());
        assert!(Hnsw::deserialize(&bytes, 8, Metric::L2, params(0), 7, live().skip(1)).is_none());
        let changed = live().map(|(i, mut v)| {
            if i == 1 {
                v[0] += 1.0;
            }
            (i, v)
        });
        assert!(Hnsw::deserialize(&bytes, 8, Metric::L2, params(0), 7, changed).is_none());
        assert!(Hnsw::deserialize(
            &bytes[..bytes.len() - 1],
            8,
            Metric::L2,
            params(0),
            7,
            live()
        )
        .is_none());
    }
}
