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
    /// external id → newest slot
    current: HashMap<u64, u32>,
    entry: Option<u32>,
    max_level: usize,
    rng: u64,
    dead: usize,
}

/// Information needed to roll back an `insert` / `remove`.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Undo {
    Insert { slot: u32, prev: Option<u32> },
    Remove { slot: u32 },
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
            current: HashMap::new(),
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
        let prev = self.current.insert(ext, slot);
        if let Some(p) = prev {
            self.del_gen[p as usize] = gen;
            self.dead += 1;
        }

        let Some(mut ep) = self.entry else {
            self.entry = Some(slot);
            self.max_level = level;
            return Undo::Insert { slot, prev };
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
        Undo::Insert { slot, prev }
    }

    /// Retire the current vector of `ext` at generation `gen`.
    pub fn remove(&mut self, ext: u64, gen: u64) -> Option<Undo> {
        let slot = self.current.remove(&ext)?;
        self.del_gen[slot as usize] = gen;
        self.dead += 1;
        Some(Undo::Remove { slot })
    }

    pub fn undo(&mut self, u: Undo) {
        match u {
            Undo::Insert { slot, prev } => {
                let s = slot as usize;
                self.del_gen[s] = self.ins_gen[s]; // never visible
                self.dead += 1;
                let ext = self.ext[s];
                match prev {
                    Some(p) => {
                        self.del_gen[p as usize] = LIVE;
                        self.dead -= 1;
                        self.current.insert(ext, p);
                    }
                    None => {
                        self.current.remove(&ext);
                    }
                }
            }
            Undo::Remove { slot } => {
                self.del_gen[slot as usize] = LIVE;
                self.dead -= 1;
                self.current.insert(self.ext[slot as usize], slot);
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
}
