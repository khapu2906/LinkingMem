//! Secondary property indexes and the filter planner.
//!
//! `create_index("user_id")` maintains `(key, encoded value, node_id)` entries
//! for every node whose props contain an indexable value under that key. The
//! planner turns a [`Filter`] into a candidate node set using these indexes
//! (and the label index) when possible; callers fall back to scanning or to
//! in-graph filtering otherwise.

use std::collections::HashSet;

use redb::ReadableTable;

use crate::db::{read_node, ReadTx, WriteTx};
use crate::error::Result;
use crate::filter::Filter;
use crate::model::{Node, NodeId};
use crate::schema::*;
use crate::value::{Props, Value};

// ── order-preserving value encoding ──────────────────────────────────────────

const T_NULL: u8 = 0;
const T_BOOL: u8 = 1;
const T_INT: u8 = 2;
const T_FLOAT: u8 = 3;
const T_STR: u8 = 4;
const T_BYTES: u8 = 5;

fn enc_int(i: i64) -> Vec<u8> {
    let mut v = vec![T_INT];
    v.extend_from_slice(&((i as u64) ^ (1 << 63)).to_be_bytes());
    v
}

fn enc_float(f: f64) -> Vec<u8> {
    let b = f.to_bits();
    let b = if f.is_sign_negative() {
        !b
    } else {
        b | (1 << 63)
    };
    let mut v = vec![T_FLOAT];
    v.extend_from_slice(&b.to_be_bytes());
    v
}

/// Canonical, order-preserving key bytes for an indexable value. Integral
/// floats encode as ints so `Eq(2)` and `Eq(2.0)` hit the same entries
/// (matching `Filter`'s loose numeric equality). Lists, maps and NaN are not
/// indexable.
pub(crate) fn encode_value(v: &Value) -> Option<Vec<u8>> {
    Some(match v {
        Value::Null => vec![T_NULL],
        Value::Bool(b) => vec![T_BOOL, *b as u8],
        Value::Int(i) => enc_int(*i),
        Value::Float(f) if f.is_nan() => return None,
        Value::Float(f) if f.fract() == 0.0 && f.abs() < 9.2e18 => enc_int(*f as i64),
        Value::Float(f) => enc_float(*f),
        Value::String(s) => {
            let mut v = vec![T_STR];
            v.extend_from_slice(s.as_bytes());
            v
        }
        Value::Bytes(b) => {
            let mut v = vec![T_BYTES];
            v.extend_from_slice(b);
            v
        }
        Value::List(_) | Value::Map(_) => return None,
    })
}

// ── planner ──────────────────────────────────────────────────────────────────

/// Candidate node ids (sorted, unique) for a filter. When `exact` is true the
/// set is precisely the matching nodes; otherwise it is a superset that still
/// needs `Filter::matches`.
#[derive(Debug)]
pub(crate) struct Plan {
    pub ids: Vec<u64>,
    pub exact: bool,
}

pub(crate) struct Planner<'a, P, L> {
    pub indexed: &'a HashSet<String>,
    pub prop: &'a P,
    pub label: &'a L,
    /// Give up (return `None`) once a candidate set exceeds this size.
    pub cap: usize,
}

type IdxKey = (&'static str, &'static [u8], u64);

impl<P, L> Planner<'_, P, L>
where
    P: ReadableTable<IdxKey, ()>,
    L: ReadableTable<(&'static str, u64), ()>,
{
    fn scan_prop(&self, key: &str, lo: &[u8], hi: &[u8], out: &mut Vec<u64>) -> Result<bool> {
        if lo > hi {
            return Ok(true);
        }
        for item in self
            .prop
            .range::<(&str, &[u8], u64)>((key, lo, 0)..=(key, hi, u64::MAX))?
        {
            out.push(item?.0.value().2);
            if out.len() > self.cap {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn eq(&self, key: &str, v: &Value, out: &mut Vec<u64>) -> Result<Option<()>> {
        let Some(e) = encode_value(v) else {
            return Ok(None);
        };
        Ok(self.scan_prop(key, &e, &e, out)?.then_some(()))
    }

    /// Whether `plan` could ever produce a candidate set for `f` (structural
    /// check, no I/O).
    pub fn plannable(&self, f: &Filter) -> bool {
        match f {
            Filter::Label(_) => true,
            Filter::Eq(k, _) | Filter::In(k, _) => self.indexed.contains(k),
            Filter::Range { key, .. } => self.indexed.contains(key),
            Filter::And(fs) => fs.iter().any(|c| self.plannable(c)),
            Filter::Or(fs) => !fs.is_empty() && fs.iter().all(|c| self.plannable(c)),
            _ => false,
        }
    }

    pub fn plan(&self, f: &Filter) -> Result<Option<Plan>> {
        let exact = |mut ids: Vec<u64>| {
            ids.sort_unstable();
            ids.dedup();
            Some(Plan { ids, exact: true })
        };
        Ok(match f {
            Filter::Label(l) => {
                let mut ids = Vec::new();
                for item in self
                    .label
                    .range::<(&str, u64)>((l.as_str(), 0)..=(l.as_str(), u64::MAX))?
                {
                    ids.push(item?.0.value().1);
                    if ids.len() > self.cap {
                        return Ok(None);
                    }
                }
                exact(ids)
            }
            Filter::Eq(k, v) if self.indexed.contains(k) => {
                let mut ids = Vec::new();
                match self.eq(k, v, &mut ids)? {
                    Some(()) => exact(ids),
                    None => None,
                }
            }
            Filter::In(k, vs) if self.indexed.contains(k) => {
                let mut ids = Vec::new();
                for v in vs {
                    if self.eq(k, v, &mut ids)?.is_none() {
                        return Ok(None);
                    }
                }
                exact(ids)
            }
            Filter::Range { key, min, max } if self.indexed.contains(key) => {
                let (lo, hi) = (
                    min.unwrap_or(f64::NEG_INFINITY),
                    max.unwrap_or(f64::INFINITY),
                );
                let mut ids = Vec::new();
                // integers (and integral floats)
                let ilo = if lo.is_finite() {
                    lo.ceil().clamp(-9.2e18, 9.2e18) as i64
                } else if lo < 0.0 {
                    i64::MIN
                } else {
                    i64::MAX
                };
                let ihi = if hi.is_finite() {
                    hi.floor().clamp(-9.2e18, 9.2e18) as i64
                } else if hi < 0.0 {
                    i64::MIN
                } else {
                    i64::MAX
                };
                if ilo <= ihi && !self.scan_prop(key, &enc_int(ilo), &enc_int(ihi), &mut ids)? {
                    return Ok(None);
                }
                // non-integral floats
                if !self.scan_prop(key, &enc_float(lo), &enc_float(hi), &mut ids)? {
                    return Ok(None);
                }
                exact(ids)
            }
            Filter::And(fs) => {
                let mut best: Option<Plan> = None;
                let mut all_exact = true;
                for c in fs {
                    match self.plan(c)? {
                        None => all_exact = false,
                        Some(p) => {
                            all_exact &= p.exact;
                            best = Some(match best {
                                None => p,
                                Some(b) => Plan {
                                    ids: intersect(&b.ids, &p.ids),
                                    exact: true,
                                },
                            });
                        }
                    }
                }
                best.map(|b| Plan {
                    ids: b.ids,
                    exact: all_exact,
                })
            }
            Filter::Or(fs) => {
                let mut ids = Vec::new();
                let mut all_exact = true;
                for c in fs {
                    match self.plan(c)? {
                        None => return Ok(None),
                        Some(p) => {
                            all_exact &= p.exact;
                            ids.extend(p.ids);
                            if ids.len() > self.cap {
                                return Ok(None);
                            }
                        }
                    }
                }
                ids.sort_unstable();
                ids.dedup();
                Some(Plan {
                    ids,
                    exact: all_exact,
                })
            }
            _ => None,
        })
    }
}

fn intersect(a: &[u64], b: &[u64]) -> Vec<u64> {
    let (mut i, mut j, mut out) = (0, 0, Vec::new());
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out
}

fn indexed_keys(t: &impl ReadableTable<&'static str, ()>) -> Result<HashSet<String>> {
    let mut out = HashSet::new();
    for item in t.iter()? {
        out.insert(item?.0.value().to_owned());
    }
    Ok(out)
}

/// Read API shared by both transaction types.
macro_rules! index_read_api {
    () => {
        /// Names of indexed property keys.
        pub fn indexes(&self) -> Result<Vec<String>> {
            let mut v: Vec<String> = indexed_keys(&self.tx.open_table(INDEXES)?)?
                .into_iter()
                .collect();
            v.sort();
            Ok(v)
        }

        /// All nodes matching `f`, in id order. Uses property / label indexes
        /// when the filter allows it, otherwise scans every node.
        pub fn find_nodes(&self, f: &Filter) -> Result<Vec<Node>> {
            let nodes = self.tx.open_table(NODES)?;
            let indexed = indexed_keys(&self.tx.open_table(INDEXES)?)?;
            let plan = Planner {
                indexed: &indexed,
                prop: &self.tx.open_table(PROP_IDX)?,
                label: &self.tx.open_table(NODE_LABEL)?,
                cap: usize::MAX,
            }
            .plan(f)?;
            let mut out = Vec::new();
            match plan {
                Some(p) => {
                    for id in p.ids {
                        if let Some(n) = read_node(&nodes, NodeId(id))? {
                            if p.exact || f.matches(&n) {
                                out.push(n);
                            }
                        }
                    }
                }
                None => {
                    for item in nodes.iter()? {
                        let (k, _) = item?;
                        if let Some(n) = read_node(&nodes, NodeId(k.value()))? {
                            if f.matches(&n) {
                                out.push(n);
                            }
                        }
                    }
                }
            }
            Ok(out)
        }
    };
}

impl ReadTx<'_> {
    index_read_api!();

    /// Plan `f` against this snapshot's indexes with a candidate cap.
    ///
    /// To avoid wasting a long index scan on a non-selective filter, it first
    /// probes with a small cap; if that overflows, `estimate()` (matching
    /// count extrapolated from a node sample) decides whether a full scan up
    /// to `cap` is worthwhile.
    pub(crate) fn plan_filter(
        &self,
        f: &Filter,
        cap: usize,
        estimate: impl FnOnce() -> usize,
    ) -> Result<Option<Plan>> {
        const PROBE: usize = 1024;
        let indexed = indexed_keys(&self.tx.open_table(INDEXES)?)?;
        let prop = self.tx.open_table(PROP_IDX)?;
        let label = self.tx.open_table(NODE_LABEL)?;
        let mut planner = Planner {
            indexed: &indexed,
            prop: &prop,
            label: &label,
            cap: cap.min(PROBE),
        };
        if !planner.plannable(f) {
            return Ok(None);
        }
        if let Some(p) = planner.plan(f)? {
            return Ok(Some(p));
        }
        if cap <= PROBE || estimate() > cap {
            return Ok(None);
        }
        planner.cap = cap;
        planner.plan(f)
    }
}

impl WriteTx<'_> {
    index_read_api!();

    /// Index property `key` on all nodes (existing and future). Idempotent.
    pub fn create_index(&self, key: &str) -> Result<()> {
        if self.tx.open_table(INDEXES)?.get(key)?.is_some() {
            return Ok(());
        }
        self.tx.open_table(INDEXES)?.insert(key, ())?;
        let mut entries: Vec<(Vec<u8>, u64)> = Vec::new();
        {
            let nodes = self.tx.open_table(NODES)?;
            for item in nodes.iter()? {
                let (k, v) = item?;
                let rec: NodeRecord = decode(v.value())?;
                if let Some(e) = rec.props.get(key).and_then(encode_value) {
                    entries.push((e, k.value()));
                }
            }
        }
        let mut idx = self.tx.open_table(PROP_IDX)?;
        for (e, id) in entries {
            idx.insert((key, e.as_slice(), id), ())?;
        }
        Ok(())
    }

    /// Remove the index on `key`. Returns `false` if it did not exist.
    pub fn drop_index(&self, key: &str) -> Result<bool> {
        if self.tx.open_table(INDEXES)?.remove(key)?.is_none() {
            return Ok(false);
        }
        let mut idx = self.tx.open_table(PROP_IDX)?;
        let empty: &[u8] = &[];
        let mut doomed: Vec<(Vec<u8>, u64)> = Vec::new();
        for item in idx.range::<(&str, &[u8], u64)>((key, empty, 0)..)? {
            let (k, _) = item?;
            let (k, e, id) = k.value();
            if k != key {
                break;
            }
            doomed.push((e.to_vec(), id));
        }
        for (e, id) in doomed {
            idx.remove((key, e.as_slice(), id))?;
        }
        Ok(true)
    }

    /// Add (`add = true`) or remove index entries for `node`'s props.
    pub(crate) fn index_props(&self, node: NodeId, props: &Props, add: bool) -> Result<()> {
        let keys = indexed_keys(&self.tx.open_table(INDEXES)?)?;
        if keys.is_empty() {
            return Ok(());
        }
        let mut idx = self.tx.open_table(PROP_IDX)?;
        for k in &keys {
            if let Some(e) = props.get(k).and_then(encode_value) {
                if add {
                    idx.insert((k.as_str(), e.as_slice(), node.0), ())?;
                } else {
                    idx.remove((k.as_str(), e.as_slice(), node.0))?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoding_preserves_numeric_order_and_loose_equality() {
        let xs = [-1e300, -5.5, -1.0, -0.25, 0.0, 0.25, 1.0, 2.5, 1e300];
        let fl: Vec<Vec<u8>> = xs.iter().map(|&x| enc_float(x)).collect();
        assert!(fl.windows(2).all(|w| w[0] < w[1]));
        let is: Vec<Vec<u8>> = [i64::MIN, -3, 0, 7, i64::MAX]
            .iter()
            .map(|&i| enc_int(i))
            .collect();
        assert!(is.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(
            encode_value(&Value::Float(2.0)),
            encode_value(&Value::Int(2))
        );
        assert_eq!(encode_value(&Value::Float(f64::NAN)), None);
        assert_eq!(encode_value(&Value::List(vec![])), None);
    }
}
