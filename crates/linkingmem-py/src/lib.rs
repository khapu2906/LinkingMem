//! Python bindings for `linkingmem-core` (module `linkingmem._native`).
//!
//! Design mirrors Python's `sqlite3`: `open()` returns a `Database`; work
//! happens in transactions used as context managers. Node / edge ids are
//! plain `int`s, props are `dict`s, vectors are any float sequence or buffer
//! (lists, `array.array`, NumPy float32/float64 arrays).

use std::sync::{Arc, Mutex};

use linkingmem_core as lm;
use pyo3::buffer::PyBuffer;
use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};

// ── errors ───────────────────────────────────────────────────────────────────

create_exception!(
    linkingmem,
    LinkingMemError,
    PyException,
    "Base class for LinkingMem errors."
);
create_exception!(
    linkingmem,
    NotFoundError,
    LinkingMemError,
    "A node, edge or vector space does not exist."
);
create_exception!(
    linkingmem,
    ConflictError,
    LinkingMemError,
    "Conflicting definition (e.g. a space re-created with another dim)."
);
create_exception!(
    linkingmem,
    InvalidVectorError,
    LinkingMemError,
    "Wrong dimension, NaN/inf, or zero vector in a cosine space."
);
create_exception!(
    linkingmem,
    TransactionClosedError,
    LinkingMemError,
    "The transaction was already committed, rolled back or closed."
);

fn err(e: lm::Error) -> PyErr {
    let msg = e.to_string();
    match e {
        lm::Error::NodeNotFound(_) | lm::Error::EdgeNotFound(_) | lm::Error::SpaceNotFound(_) => {
            NotFoundError::new_err(msg)
        }
        lm::Error::SpaceConflict(_) => ConflictError::new_err(msg),
        lm::Error::DimensionMismatch { .. } | lm::Error::InvalidVector(_) => {
            InvalidVectorError::new_err(msg)
        }
        _ => LinkingMemError::new_err(msg),
    }
}

trait OrPy<T> {
    fn py_err(self) -> PyResult<T>;
}
impl<T> OrPy<T> for lm::Result<T> {
    fn py_err(self) -> PyResult<T> {
        self.map_err(err)
    }
}

// ── value conversion ─────────────────────────────────────────────────────────

fn to_value(obj: &Bound<'_, PyAny>) -> PyResult<lm::Value> {
    if obj.is_none() {
        return Ok(lm::Value::Null);
    }
    // bool before int: Python bools are ints
    if let Ok(b) = obj.cast::<PyBool>() {
        return Ok(lm::Value::Bool(b.is_true()));
    }
    if obj.is_instance_of::<PyInt>() {
        return Ok(lm::Value::Int(obj.extract::<i64>()?));
    }
    if obj.is_instance_of::<PyFloat>() {
        return Ok(lm::Value::Float(obj.extract::<f64>()?));
    }
    if let Ok(s) = obj.cast::<PyString>() {
        return Ok(lm::Value::String(s.extract::<String>()?));
    }
    if let Ok(b) = obj.cast::<PyBytes>() {
        return Ok(lm::Value::Bytes(b.as_bytes().to_vec()));
    }
    if let Ok(d) = obj.cast::<PyDict>() {
        return Ok(lm::Value::Map(dict_to_props(d)?));
    }
    if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
        let mut v = Vec::new();
        for item in obj.try_iter()? {
            v.push(to_value(&item?)?);
        }
        return Ok(lm::Value::List(v));
    }
    Err(PyTypeError::new_err(format!(
        "unsupported property type: {}",
        obj.get_type().name()?
    )))
}

fn dict_to_props(d: &Bound<'_, PyDict>) -> PyResult<lm::Props> {
    let mut p = lm::Props::new();
    for (k, v) in d.iter() {
        let key: String = k
            .extract()
            .map_err(|_| PyTypeError::new_err("property keys must be str"))?;
        p.insert(key, to_value(&v)?);
    }
    Ok(p)
}

fn props_arg(obj: Option<&Bound<'_, PyAny>>) -> PyResult<lm::Props> {
    match obj {
        None => Ok(lm::Props::new()),
        Some(o) if o.is_none() => Ok(lm::Props::new()),
        Some(o) => dict_to_props(
            o.cast::<PyDict>()
                .map_err(|_| PyTypeError::new_err("props must be a dict"))?,
        ),
    }
}

fn from_value<'py>(py: Python<'py>, v: &lm::Value) -> PyResult<Bound<'py, PyAny>> {
    Ok(match v {
        lm::Value::Null => py.None().into_bound(py),
        lm::Value::Bool(b) => PyBool::new(py, *b).to_owned().into_any(),
        lm::Value::Int(i) => i.into_pyobject(py)?.into_any(),
        lm::Value::Float(f) => f.into_pyobject(py)?.into_any(),
        lm::Value::String(s) => PyString::new(py, s).into_any(),
        lm::Value::Bytes(b) => PyBytes::new(py, b).into_any(),
        lm::Value::List(xs) => {
            let items = xs
                .iter()
                .map(|x| from_value(py, x))
                .collect::<PyResult<Vec<_>>>()?;
            PyList::new(py, items)?.into_any()
        }
        lm::Value::Map(m) => props_to_dict(py, m)?.into_any(),
    })
}

fn props_to_dict<'py>(py: Python<'py>, p: &lm::Props) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (k, v) in p {
        d.set_item(k, from_value(py, v)?)?;
    }
    Ok(d)
}

/// Accept any float sequence; fast paths for float32 / float64 buffers.
fn to_vector(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    let py = obj.py();
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err("vector must be a sequence of floats"));
    }
    if let Ok(buf) = PyBuffer::<f32>::get(obj) {
        return buf.to_vec(py);
    }
    if let Ok(buf) = PyBuffer::<f64>::get(obj) {
        return Ok(buf.to_vec(py)?.into_iter().map(|x| x as f32).collect());
    }
    obj.extract::<Vec<f32>>()
        .map_err(|_| PyTypeError::new_err("vector must be a sequence of floats"))
}

fn direction(s: &str) -> PyResult<lm::Direction> {
    match s {
        "out" => Ok(lm::Direction::Out),
        "in" => Ok(lm::Direction::In),
        "both" => Ok(lm::Direction::Both),
        _ => Err(PyValueError::new_err(
            "direction must be 'out', 'in' or 'both'",
        )),
    }
}

fn metric(s: &str) -> PyResult<lm::Metric> {
    match s.to_ascii_lowercase().as_str() {
        "cosine" => Ok(lm::Metric::Cosine),
        "dot" => Ok(lm::Metric::Dot),
        "l2" | "euclidean" => Ok(lm::Metric::L2),
        _ => Err(PyValueError::new_err(
            "metric must be 'cosine', 'dot' or 'l2'",
        )),
    }
}

fn metric_name(m: lm::Metric) -> &'static str {
    match m {
        lm::Metric::Cosine => "cosine",
        lm::Metric::Dot => "dot",
        lm::Metric::L2 => "l2",
    }
}

// ── filters ──────────────────────────────────────────────────────────────────

/// Composable node predicate: `Filter.eq("user_id", "u1") & Filter.gte("ts", t0)`.
#[pyclass(frozen, name = "Filter", module = "linkingmem", from_py_object)]
#[derive(Clone)]
struct PyFilter {
    f: lm::Filter,
}

#[pymethods]
impl PyFilter {
    #[staticmethod]
    fn eq(key: String, value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            f: lm::Filter::Eq(key, to_value(value)?),
        })
    }
    #[staticmethod]
    fn is_in(key: String, values: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut vs = Vec::new();
        for v in values.try_iter()? {
            vs.push(to_value(&v?)?);
        }
        Ok(Self {
            f: lm::Filter::In(key, vs),
        })
    }
    #[staticmethod]
    fn gte(key: String, value: f64) -> Self {
        Self {
            f: lm::Filter::gte(key, value),
        }
    }
    #[staticmethod]
    fn lte(key: String, value: f64) -> Self {
        Self {
            f: lm::Filter::lte(key, value),
        }
    }
    #[staticmethod]
    fn between(key: String, lo: f64, hi: f64) -> Self {
        Self {
            f: lm::Filter::between(key, lo, hi),
        }
    }
    #[staticmethod]
    fn exists(key: String) -> Self {
        Self {
            f: lm::Filter::exists(key),
        }
    }
    #[staticmethod]
    fn label(label: String) -> Self {
        Self {
            f: lm::Filter::label(label),
        }
    }
    fn __and__(&self, other: &PyFilter) -> Self {
        Self {
            f: self.f.clone().and(other.f.clone()),
        }
    }
    fn __or__(&self, other: &PyFilter) -> Self {
        Self {
            f: self.f.clone().or(other.f.clone()),
        }
    }
    fn __invert__(&self) -> Self {
        Self {
            f: self.f.clone().not(),
        }
    }
    fn __repr__(&self) -> String {
        format!("Filter({:?})", self.f)
    }
}

/// `Filter`, or a dict shorthand `{"user_id": "u1", "tag": ["a", "b"]}`
/// (all keys must match; list values mean "any of").
fn filter_arg(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<lm::Filter>> {
    let Some(o) = obj else { return Ok(None) };
    if o.is_none() {
        return Ok(None);
    }
    if let Ok(f) = o.cast::<PyFilter>() {
        return Ok(Some(f.get().f.clone()));
    }
    if let Ok(d) = o.cast::<PyDict>() {
        let mut parts = Vec::new();
        for (k, v) in d.iter() {
            let key: String = k.extract()?;
            parts.push(
                if v.is_instance_of::<PyList>() || v.is_instance_of::<PyTuple>() {
                    PyFilter::is_in(key, &v)?.f
                } else {
                    lm::Filter::Eq(key, to_value(&v)?)
                },
            );
        }
        return Ok(Some(if parts.len() == 1 {
            parts.pop().unwrap()
        } else {
            lm::Filter::And(parts)
        }));
    }
    Err(PyTypeError::new_err("filter must be a Filter or a dict"))
}

fn scoring_arg(obj: Option<&Bound<'_, PyAny>>) -> PyResult<lm::Scoring> {
    let Some(o) = obj else {
        return Ok(lm::Scoring::balanced());
    };
    if let Ok(s) = o.extract::<String>() {
        return match s.as_str() {
            "balanced" => Ok(lm::Scoring::balanced()),
            "semantic" => Ok(lm::Scoring::semantic()),
            "relationship" => Ok(lm::Scoring::relationship()),
            "entity" => Ok(lm::Scoring::entity()),
            _ => Err(PyValueError::new_err(
                "scoring must be balanced|semantic|relationship|entity or (alpha, beta, gamma)",
            )),
        };
    }
    let (alpha, beta, gamma): (f32, f32, f32) = o.extract()?;
    Ok(lm::Scoring { alpha, beta, gamma })
}

fn traversal(
    hops: u32,
    dir: &str,
    labels: Option<Vec<String>>,
    max_nodes: Option<usize>,
) -> PyResult<lm::Traversal> {
    let mut t = lm::Traversal::default()
        .hops(hops)
        .direction(direction(dir)?);
    if let Some(l) = labels {
        t = t.labels(l);
    }
    if let Some(n) = max_nodes {
        t = t.max_nodes(n);
    }
    Ok(t)
}

// ── result types ─────────────────────────────────────────────────────────────

#[pyclass(frozen, get_all, name = "Node", module = "linkingmem")]
struct PyNode {
    id: u64,
    label: String,
    key: Option<String>,
    props: Py<PyDict>,
}

#[pymethods]
impl PyNode {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "Node(id={}, label={:?}, key={:?}, props={})",
            self.id,
            self.label,
            self.key,
            self.props.bind(py).repr()?
        ))
    }
    fn __getitem__<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Bound<'py, PyAny>> {
        self.props.bind(py).as_any().get_item(key)
    }
}

fn node(py: Python<'_>, n: lm::Node) -> PyResult<PyNode> {
    Ok(PyNode {
        id: n.id.0,
        label: n.label,
        key: n.key,
        props: props_to_dict(py, &n.props)?.unbind(),
    })
}

#[pyclass(frozen, get_all, name = "Edge", module = "linkingmem")]
struct PyEdge {
    id: u64,
    src: u64,
    dst: u64,
    label: String,
    weight: f32,
    props: Py<PyDict>,
}

#[pymethods]
impl PyEdge {
    fn __repr__(&self) -> String {
        format!(
            "Edge(id={}, {} -[{}:{}]-> {})",
            self.id, self.src, self.label, self.weight, self.dst
        )
    }
}

fn edge(py: Python<'_>, e: lm::Edge) -> PyResult<PyEdge> {
    Ok(PyEdge {
        id: e.id.0,
        src: e.from.0,
        dst: e.to.0,
        label: e.label,
        weight: e.weight,
        props: props_to_dict(py, &e.props)?.unbind(),
    })
}

#[pyclass(frozen, get_all, name = "Hit", module = "linkingmem")]
struct PyHit {
    node: u64,
    distance: f32,
    similarity: f32,
}

#[pymethods]
impl PyHit {
    fn __repr__(&self) -> String {
        format!(
            "Hit(node={}, similarity={:.4}, distance={:.4})",
            self.node, self.similarity, self.distance
        )
    }
}

impl From<lm::Hit> for PyHit {
    fn from(h: lm::Hit) -> Self {
        Self {
            node: h.node.0,
            distance: h.distance,
            similarity: h.similarity,
        }
    }
}

#[pyclass(frozen, get_all, name = "Visit", module = "linkingmem")]
struct PyVisit {
    node: u64,
    hops: u32,
    via: Option<u64>,
    weight: f32,
}

#[pymethods]
impl PyVisit {
    fn __repr__(&self) -> String {
        format!(
            "Visit(node={}, hops={}, via={:?}, weight={})",
            self.node, self.hops, self.via, self.weight
        )
    }
}

impl From<lm::Visit> for PyVisit {
    fn from(v: lm::Visit) -> Self {
        Self {
            node: v.node.0,
            hops: v.hops,
            via: v.via.map(|e| e.0),
            weight: v.weight,
        }
    }
}

#[pyclass(frozen, get_all, name = "Scored", module = "linkingmem")]
struct PyScored {
    node: u64,
    score: f32,
    similarity: f32,
    hops: u32,
    via: Option<u64>,
    is_seed: bool,
}

#[pymethods]
impl PyScored {
    fn __repr__(&self) -> String {
        format!(
            "Scored(node={}, score={:.4}, similarity={:.4}, hops={}, is_seed={})",
            self.node, self.score, self.similarity, self.hops, self.is_seed
        )
    }
}

impl From<lm::Scored> for PyScored {
    fn from(s: lm::Scored) -> Self {
        Self {
            node: s.node.0,
            score: s.score,
            similarity: s.similarity,
            hops: s.hops,
            via: s.via.map(|e| e.0),
            is_seed: s.is_seed,
        }
    }
}

#[pyclass(frozen, get_all, name = "Space", module = "linkingmem")]
struct PySpace {
    name: String,
    dim: usize,
    metric: &'static str,
    len: u64,
}

#[pymethods]
impl PySpace {
    fn __repr__(&self) -> String {
        format!(
            "Space(name={:?}, dim={}, metric={:?}, len={})",
            self.name, self.dim, self.metric, self.len
        )
    }
}

impl From<lm::SpaceInfo> for PySpace {
    fn from(s: lm::SpaceInfo) -> Self {
        Self {
            name: s.name,
            dim: s.dim,
            metric: metric_name(s.metric),
            len: s.len,
        }
    }
}

// ── transactions ─────────────────────────────────────────────────────────────

fn closed() -> PyErr {
    TransactionClosedError::new_err("transaction is closed")
}

/// Read-only snapshot. Use as a context manager or call `close()`.
#[pyclass(unsendable, name = "ReadTransaction", module = "linkingmem")]
struct PyReadTx {
    tx: Option<lm::ReadTx<'static>>,
}

/// Read/write transaction. As a context manager it commits on success and
/// rolls back if the block raises.
#[pyclass(unsendable, name = "WriteTransaction", module = "linkingmem")]
struct PyWriteTx {
    tx: Option<lm::WriteTx<'static>>,
}

impl PyReadTx {
    fn inner(&self) -> PyResult<&lm::ReadTx<'static>> {
        self.tx.as_ref().ok_or_else(closed)
    }
}

impl PyWriteTx {
    fn inner(&self) -> PyResult<&lm::WriteTx<'static>> {
        self.tx.as_ref().ok_or_else(closed)
    }
}

/// Read methods shared by both transaction types.
macro_rules! read_methods {
    ($t:ty) => {
        #[pymethods]
        impl $t {
            fn get_node(&self, py: Python<'_>, id: u64) -> PyResult<Option<PyNode>> {
                self.inner()?.get_node(lm::NodeId(id)).py_err()?.map(|n| node(py, n)).transpose()
            }
            fn get_node_by_key(&self, py: Python<'_>, key: &str) -> PyResult<Option<PyNode>> {
                self.inner()?.get_node_by_key(key).py_err()?.map(|n| node(py, n)).transpose()
            }
            fn get_edge(&self, py: Python<'_>, id: u64) -> PyResult<Option<PyEdge>> {
                self.inner()?.get_edge(lm::EdgeId(id)).py_err()?.map(|e| edge(py, e)).transpose()
            }
            #[pyo3(signature = (node, direction = "both"))]
            fn edges(&self, py: Python<'_>, node: u64, direction: &str) -> PyResult<Vec<PyEdge>> {
                self.inner()?
                    .edges(lm::NodeId(node), self::direction(direction)?)
                    .py_err()?
                    .into_iter()
                    .map(|e| edge(py, e))
                    .collect()
            }
            #[pyo3(signature = (node, direction = "both"))]
            fn neighbors(&self, node: u64, direction: &str) -> PyResult<Vec<u64>> {
                Ok(self
                    .inner()?
                    .neighbors(lm::NodeId(node), self::direction(direction)?)
                    .py_err()?
                    .into_iter()
                    .map(|n| n.0)
                    .collect())
            }
            fn nodes_by_label(&self, label: &str) -> PyResult<Vec<u64>> {
                Ok(self.inner()?.nodes_by_label(label).py_err()?.into_iter().map(|n| n.0).collect())
            }
            /// All nodes matching `filter` (a `Filter` or dict), using indexes when possible.
            fn find_nodes(&self, py: Python<'_>, filter: &Bound<'_, PyAny>) -> PyResult<Vec<PyNode>> {
                let f = filter_arg(Some(filter))?.ok_or_else(|| PyValueError::new_err("filter required"))?;
                self.inner()?.find_nodes(&f).py_err()?.into_iter().map(|n| node(py, n)).collect()
            }
            fn node_count(&self) -> PyResult<u64> {
                self.inner()?.node_count().py_err()
            }
            fn edge_count(&self) -> PyResult<u64> {
                self.inner()?.edge_count().py_err()
            }
            fn get_vector(&self, node: u64, space: &str) -> PyResult<Option<Vec<f32>>> {
                self.inner()?.get_vector(lm::NodeId(node), space).py_err()
            }
            fn spaces(&self) -> PyResult<Vec<PySpace>> {
                Ok(self.inner()?.spaces().py_err()?.into_iter().map(Into::into).collect())
            }
            fn indexes(&self) -> PyResult<Vec<String>> {
                self.inner()?.indexes().py_err()
            }
            /// Breadth-first expansion from `seeds`.
            #[pyo3(signature = (seeds, hops = 2, direction = "both", labels = None, max_nodes = None))]
            fn bfs(
                &self,
                seeds: Vec<u64>,
                hops: u32,
                direction: &str,
                labels: Option<Vec<String>>,
                max_nodes: Option<usize>,
            ) -> PyResult<Vec<PyVisit>> {
                let t = traversal(hops, direction, labels, max_nodes)?;
                let seeds: Vec<lm::NodeId> = seeds.into_iter().map(lm::NodeId).collect();
                Ok(self.inner()?.bfs(&seeds, &t).py_err()?.into_iter().map(Into::into).collect())
            }
        }
    };
}
read_methods!(PyReadTx);
read_methods!(PyWriteTx);

fn search_query<'a>(
    space: &'a str,
    v: &'a [f32],
    k: usize,
    filter: Option<lm::Filter>,
    ef: Option<usize>,
) -> lm::SearchQuery<'a> {
    let mut q = lm::SearchQuery::new(space, v).k(k);
    q.filter = filter;
    q.ef = ef;
    q
}

#[allow(clippy::too_many_arguments)]
fn hybrid_query<'a>(
    q: lm::SearchQuery<'a>,
    hops: u32,
    dir: &str,
    labels: Option<Vec<String>>,
    max_nodes: usize,
    scoring: lm::Scoring,
    limit: usize,
) -> PyResult<lm::HybridQuery<'a>> {
    Ok(lm::HybridQuery::new(q)
        .expand(traversal(hops, dir, labels, Some(max_nodes))?)
        .scoring(scoring)
        .limit(limit))
}

#[pymethods]
impl PyReadTx {
    /// k nearest nodes in `space`. `filter` is a `Filter` or dict.
    #[pyo3(signature = (space, vector, k = 10, filter = None, ef = None))]
    fn search(
        &self,
        space: &str,
        vector: &Bound<'_, PyAny>,
        k: usize,
        filter: Option<&Bound<'_, PyAny>>,
        ef: Option<usize>,
    ) -> PyResult<Vec<PyHit>> {
        let v = to_vector(vector)?;
        let q = search_query(space, &v, k, filter_arg(filter)?, ef);
        Ok(self
            .inner()?
            .search(&q)
            .py_err()?
            .into_iter()
            .map(Into::into)
            .collect())
    }

    /// Vector search → graph expansion → re-ranking by
    /// `alpha·similarity + beta·proximity + gamma·node_weight`.
    #[pyo3(signature = (space, vector, k = 10, filter = None, ef = None, hops = 1,
                        direction = "both", labels = None, max_nodes = 200,
                        scoring = None, limit = 20))]
    #[allow(clippy::too_many_arguments)]
    fn hybrid_search(
        &self,
        space: &str,
        vector: &Bound<'_, PyAny>,
        k: usize,
        filter: Option<&Bound<'_, PyAny>>,
        ef: Option<usize>,
        hops: u32,
        direction: &str,
        labels: Option<Vec<String>>,
        max_nodes: usize,
        scoring: Option<&Bound<'_, PyAny>>,
        limit: usize,
    ) -> PyResult<Vec<PyScored>> {
        let v = to_vector(vector)?;
        let q = search_query(space, &v, k, filter_arg(filter)?, ef);
        let h = hybrid_query(
            q,
            hops,
            direction,
            labels,
            max_nodes,
            scoring_arg(scoring)?,
            limit,
        )?;
        Ok(self
            .inner()?
            .hybrid_search(&h)
            .py_err()?
            .into_iter()
            .map(Into::into)
            .collect())
    }

    fn close(&mut self) {
        self.tx = None;
    }
    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    #[pyo3(signature = (*_args))]
    fn __exit__(&mut self, _args: &Bound<'_, PyTuple>) -> bool {
        self.tx = None;
        false
    }
}

#[pymethods]
impl PyWriteTx {
    /// Insert a node; `vectors` maps space name → vector.
    #[pyo3(signature = (label, props = None, vectors = None))]
    fn insert_node(
        &self,
        label: &str,
        props: Option<&Bound<'_, PyAny>>,
        vectors: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<u64> {
        let tx = self.inner()?;
        let id = tx.insert_node(label, props_arg(props)?).py_err()?;
        set_vectors(tx, id, vectors)?;
        Ok(id.0)
    }

    /// Insert or replace (by unique `key`) a node; id and edges are kept.
    #[pyo3(signature = (key, label, props = None, vectors = None))]
    fn upsert_node(
        &self,
        key: &str,
        label: &str,
        props: Option<&Bound<'_, PyAny>>,
        vectors: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<u64> {
        let tx = self.inner()?;
        let id = tx.upsert_node(key, label, props_arg(props)?).py_err()?;
        set_vectors(tx, id, vectors)?;
        Ok(id.0)
    }

    fn set_node_props(&self, id: u64, props: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner()?
            .set_node_props(lm::NodeId(id), props_arg(Some(props))?)
            .py_err()
    }
    fn merge_node_props(&self, id: u64, props: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner()?
            .merge_node_props(lm::NodeId(id), props_arg(Some(props))?)
            .py_err()
    }
    /// Delete a node, its edges and vectors. Returns False if it did not exist.
    fn delete_node(&self, id: u64) -> PyResult<bool> {
        self.inner()?.delete_node(lm::NodeId(id)).py_err()
    }

    #[pyo3(signature = (src, dst, label, weight = 1.0, props = None))]
    fn insert_edge(
        &self,
        src: u64,
        dst: u64,
        label: &str,
        weight: f32,
        props: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<u64> {
        Ok(self
            .inner()?
            .insert_edge(
                lm::NodeId(src),
                lm::NodeId(dst),
                label,
                weight,
                props_arg(props)?,
            )
            .py_err()?
            .0)
    }
    fn set_edge_props(&self, id: u64, props: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner()?
            .set_edge_props(lm::EdgeId(id), props_arg(Some(props))?)
            .py_err()
    }
    fn set_edge_weight(&self, id: u64, weight: f32) -> PyResult<()> {
        self.inner()?
            .set_edge_weight(lm::EdgeId(id), weight)
            .py_err()
    }
    fn delete_edge(&self, id: u64) -> PyResult<bool> {
        self.inner()?.delete_edge(lm::EdgeId(id)).py_err()
    }

    /// Declare a vector space (idempotent for identical dim/metric).
    #[pyo3(signature = (name, dim, metric = "cosine"))]
    fn create_space(&self, name: &str, dim: usize, metric: &str) -> PyResult<()> {
        self.inner()?
            .create_space(name, dim, self::metric(metric)?)
            .py_err()
    }
    fn set_vector(&self, node: u64, space: &str, vector: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner()?
            .set_vector(lm::NodeId(node), space, &to_vector(vector)?)
            .py_err()
    }
    fn remove_vector(&self, node: u64, space: &str) -> PyResult<bool> {
        self.inner()?
            .remove_vector(lm::NodeId(node), space)
            .py_err()
    }
    fn create_index(&self, key: &str) -> PyResult<()> {
        self.inner()?.create_index(key).py_err()
    }
    fn drop_index(&self, key: &str) -> PyResult<bool> {
        self.inner()?.drop_index(key).py_err()
    }

    fn commit(&mut self) -> PyResult<()> {
        self.tx.take().ok_or_else(closed)?.commit().py_err()
    }
    fn rollback(&mut self) -> PyResult<()> {
        self.tx.take().ok_or_else(closed)?.abort().py_err()
    }
    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __exit__(
        &mut self,
        exc_type: Option<&Bound<'_, PyAny>>,
        _exc: Option<&Bound<'_, PyAny>>,
        _tb: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        if let Some(tx) = self.tx.take() {
            if exc_type.is_some_and(|t| !t.is_none()) {
                tx.abort().py_err()?;
            } else {
                tx.commit().py_err()?;
            }
        }
        Ok(false)
    }
}

fn set_vectors(
    tx: &lm::WriteTx<'_>,
    id: lm::NodeId,
    vectors: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    if let Some(vs) = vectors {
        for (space, v) in vs.iter() {
            let space: String = space.extract()?;
            tx.set_vector(id, &space, &to_vector(&v)?).py_err()?;
        }
    }
    Ok(())
}

// ── database ─────────────────────────────────────────────────────────────────

/// An open LinkingMem database file. Thread-safe; share freely.
#[pyclass(frozen, name = "Database", module = "linkingmem")]
struct PyDatabase {
    db: Mutex<Option<Arc<lm::LinkDb>>>,
    path: String,
}

impl PyDatabase {
    fn handle(&self) -> PyResult<Arc<lm::LinkDb>> {
        self.db
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| LinkingMemError::new_err("database is closed"))
    }
}

#[pymethods]
impl PyDatabase {
    #[getter]
    fn path(&self) -> &str {
        &self.path
    }

    /// Begin a read-only snapshot transaction.
    fn read(&self) -> PyResult<PyReadTx> {
        Ok(PyReadTx {
            tx: Some(self.handle()?.begin_read_owned().py_err()?),
        })
    }

    /// Begin a write transaction (waits, without holding the GIL, while
    /// another writer is active).
    fn write(&self, py: Python<'_>) -> PyResult<PyWriteTx> {
        let db = self.handle()?;
        let tx = py.detach(move || db.begin_write_owned()).py_err()?;
        Ok(PyWriteTx { tx: Some(tx) })
    }

    /// Shortcut: `search` in a fresh snapshot, releasing the GIL meanwhile.
    #[pyo3(signature = (space, vector, k = 10, filter = None, ef = None))]
    fn search(
        &self,
        py: Python<'_>,
        space: String,
        vector: &Bound<'_, PyAny>,
        k: usize,
        filter: Option<&Bound<'_, PyAny>>,
        ef: Option<usize>,
    ) -> PyResult<Vec<PyHit>> {
        let db = self.handle()?;
        let v = to_vector(vector)?;
        let f = filter_arg(filter)?;
        let hits = py
            .detach(move || {
                let rx = db.begin_read()?;
                rx.search(&search_query(&space, &v, k, f, ef))
            })
            .py_err()?;
        Ok(hits.into_iter().map(Into::into).collect())
    }

    /// Shortcut: `hybrid_search` in a fresh snapshot, releasing the GIL meanwhile.
    #[pyo3(signature = (space, vector, k = 10, filter = None, ef = None, hops = 1,
                        direction = String::from("both"), labels = None, max_nodes = 200,
                        scoring = None, limit = 20))]
    #[allow(clippy::too_many_arguments)]
    fn hybrid_search(
        &self,
        py: Python<'_>,
        space: String,
        vector: &Bound<'_, PyAny>,
        k: usize,
        filter: Option<&Bound<'_, PyAny>>,
        ef: Option<usize>,
        hops: u32,
        direction: String,
        labels: Option<Vec<String>>,
        max_nodes: usize,
        scoring: Option<&Bound<'_, PyAny>>,
        limit: usize,
    ) -> PyResult<Vec<PyScored>> {
        let db = self.handle()?;
        let v = to_vector(vector)?;
        let f = filter_arg(filter)?;
        let s = scoring_arg(scoring)?;
        // validate options while holding the GIL so errors surface as Python exceptions
        traversal(hops, &direction, labels.clone(), Some(max_nodes))?;
        let out = py
            .detach(move || {
                let rx = db.begin_read()?;
                let q = search_query(&space, &v, k, f, ef);
                let h = lm::HybridQuery::new(q)
                    .expand(lm::Traversal {
                        max_hops: hops,
                        direction: match direction.as_str() {
                            "out" => lm::Direction::Out,
                            "in" => lm::Direction::In,
                            _ => lm::Direction::Both,
                        },
                        edge_labels: labels,
                        max_nodes,
                    })
                    .scoring(s)
                    .limit(limit);
                rx.hybrid_search(&h)
            })
            .py_err()?;
        Ok(out.into_iter().map(Into::into).collect())
    }

    /// Persist vector indexes now (also done automatically on close).
    fn checkpoint(&self, py: Python<'_>) -> PyResult<()> {
        let db = self.handle()?;
        py.detach(move || db.checkpoint()).py_err()
    }

    /// Close the database. Transactions still open keep the file open until
    /// they are closed.
    fn close(&self, py: Python<'_>) {
        let db = self.db.lock().unwrap().take();
        py.detach(move || drop(db));
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    #[pyo3(signature = (*_args))]
    fn __exit__(&self, py: Python<'_>, _args: &Bound<'_, PyTuple>) -> bool {
        self.close(py);
        false
    }
    fn __repr__(&self) -> String {
        let state = if self.db.lock().unwrap().is_some() {
            "open"
        } else {
            "closed"
        };
        format!("Database({:?}, {state})", self.path)
    }
}

/// Open (or create) a database file.
#[pyfunction]
#[pyo3(signature = (path, *, graph_cache = true, ef_search = 64, hnsw_m = 16,
                    hnsw_ef_construction = 200, flat_search_threshold = 2048,
                    checkpoint_on_close = true))]
#[allow(clippy::too_many_arguments)]
fn open(
    py: Python<'_>,
    path: std::path::PathBuf,
    graph_cache: bool,
    ef_search: usize,
    hnsw_m: usize,
    hnsw_ef_construction: usize,
    flat_search_threshold: usize,
    checkpoint_on_close: bool,
) -> PyResult<PyDatabase> {
    let opts = lm::Options {
        graph_cache,
        ef_search,
        hnsw_m,
        hnsw_ef_construction,
        flat_search_threshold,
        checkpoint_on_close,
        ..lm::Options::default()
    };
    let p = path.clone();
    let db = py
        .detach(move || lm::LinkDb::open_with(&p, opts))
        .py_err()?;
    Ok(PyDatabase {
        db: Mutex::new(Some(Arc::new(db))),
        path: path.to_string_lossy().into_owned(),
    })
}

#[pymodule]
#[pyo3(name = "_native")]
fn native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add_function(wrap_pyfunction!(open, m)?)?;
    m.add_class::<PyDatabase>()?;
    m.add_class::<PyReadTx>()?;
    m.add_class::<PyWriteTx>()?;
    m.add_class::<PyFilter>()?;
    m.add_class::<PyNode>()?;
    m.add_class::<PyEdge>()?;
    m.add_class::<PyHit>()?;
    m.add_class::<PyVisit>()?;
    m.add_class::<PyScored>()?;
    m.add_class::<PySpace>()?;
    m.add("LinkingMemError", py.get_type::<LinkingMemError>())?;
    m.add("NotFoundError", py.get_type::<NotFoundError>())?;
    m.add("ConflictError", py.get_type::<ConflictError>())?;
    m.add("InvalidVectorError", py.get_type::<InvalidVectorError>())?;
    m.add(
        "TransactionClosedError",
        py.get_type::<TransactionClosedError>(),
    )?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
