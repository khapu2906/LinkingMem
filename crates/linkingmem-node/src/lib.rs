//! Node.js bindings for `linkingmem-core` (package `linkingmem`).
//!
//! Design mirrors `better-sqlite3`: `new Database(path)`; transactions are
//! objects with `commit()` / `rollback()` (no implicit `with`/context-manager
//! in JS, so call one explicitly — there is no auto-rollback on drop).
//! Node / edge ids, weights and scores all cross the boundary as plain JS
//! `number` (an id is a non-negative safe integer, exact up to 2^53-1 — far
//! beyond realistic node/edge counts). Dynamic props are plain JS objects
//! (null / bool / number / string / array / object); raw bytes are not
//! supported as a prop value in this binding (unlike the Python binding).
//! All napi-rs method/field names below are Rust `snake_case`; napi-rs
//! camelCases them automatically for JS (`get_node` → `getNode`).

use std::sync::{Arc, Mutex};

use linkingmem_core as lm;
use napi::bindgen_prelude::{Either, Either3, Float32Array, Float64Array, Object, Status};
use napi::{Error as NapiError, Result};
use napi_derive::napi;

// ── errors ───────────────────────────────────────────────────────────────────

fn err(e: lm::Error) -> NapiError {
    let tag = match &e {
        lm::Error::NodeNotFound(_) | lm::Error::EdgeNotFound(_) | lm::Error::SpaceNotFound(_) => {
            "NotFoundError"
        }
        lm::Error::SpaceConflict(_) => "ConflictError",
        lm::Error::DimensionMismatch { .. } | lm::Error::InvalidVector(_) => "InvalidVectorError",
        _ => "LinkingMemError",
    };
    let status = match &e {
        lm::Error::DimensionMismatch { .. } | lm::Error::InvalidVector(_) => Status::InvalidArg,
        _ => Status::GenericFailure,
    };
    NapiError::new(status, format!("[{tag}] {e}"))
}

trait OrNapi<T> {
    fn napi_err(self) -> Result<T>;
}
impl<T> OrNapi<T> for lm::Result<T> {
    fn napi_err(self) -> Result<T> {
        self.map_err(err)
    }
}

fn closed() -> NapiError {
    NapiError::new(
        Status::GenericFailure,
        "[TransactionClosedError] transaction is closed".to_string(),
    )
}

fn invalid_id(n: f64) -> NapiError {
    NapiError::new(
        Status::InvalidArg,
        format!("id must be a non-negative integer, got {n}"),
    )
}

fn node_id(n: f64) -> Result<lm::NodeId> {
    if !n.is_finite() || n < 0.0 || n.fract() != 0.0 {
        return Err(invalid_id(n));
    }
    Ok(lm::NodeId(n as u64))
}

fn edge_id(n: f64) -> Result<lm::EdgeId> {
    if !n.is_finite() || n < 0.0 || n.fract() != 0.0 {
        return Err(invalid_id(n));
    }
    Ok(lm::EdgeId(n as u64))
}

// ── dynamic JSON-ish value (props, filter values) ───────────────────────────

/// Any JS value usable as a prop or filter value: `null` / `boolean` /
/// `number` / `string` / array / plain object. Declared `any` on the JS side.
#[derive(Clone, Debug, Default)]
pub struct Json(pub serde_json::Value);

impl napi::bindgen_prelude::TypeName for Json {
    fn type_name() -> &'static str {
        "any"
    }
    fn value_type() -> napi::ValueType {
        napi::ValueType::Unknown
    }
}
impl napi::bindgen_prelude::ValidateNapiValue for Json {}
impl napi::bindgen_prelude::FromNapiValue for Json {
    unsafe fn from_napi_value(env: napi::sys::napi_env, v: napi::sys::napi_value) -> Result<Self> {
        Ok(Json(unsafe { serde_json::Value::from_napi_value(env, v)? }))
    }
}
impl napi::bindgen_prelude::ToNapiValue for Json {
    unsafe fn to_napi_value(env: napi::sys::napi_env, val: Self) -> Result<napi::sys::napi_value> {
        unsafe { serde_json::Value::to_napi_value(env, val.0) }
    }
}

fn json_to_value(j: serde_json::Value) -> lm::Value {
    use serde_json::Value as J;
    match j {
        J::Null => lm::Value::Null,
        J::Bool(b) => lm::Value::Bool(b),
        J::Number(n) => {
            if let Some(i) = n.as_i64() {
                lm::Value::Int(i)
            } else {
                lm::Value::Float(n.as_f64().unwrap_or(0.0))
            }
        }
        J::String(s) => lm::Value::String(s),
        J::Array(xs) => lm::Value::List(xs.into_iter().map(json_to_value).collect()),
        J::Object(m) => lm::Value::Map(m.into_iter().map(|(k, v)| (k, json_to_value(v))).collect()),
    }
}

fn value_to_json(v: &lm::Value) -> serde_json::Value {
    use serde_json::Value as J;
    match v {
        lm::Value::Null => J::Null,
        lm::Value::Bool(b) => J::Bool(*b),
        lm::Value::Int(i) => J::from(*i),
        lm::Value::Float(f) => serde_json::Number::from_f64(*f)
            .map(J::Number)
            .unwrap_or(J::Null),
        lm::Value::String(s) => J::String(s.clone()),
        // JSON has no byte-string type: not supported as a prop value in this binding.
        lm::Value::Bytes(b) => {
            J::String(format!("<{} bytes, unsupported in Node binding>", b.len()))
        }
        lm::Value::List(xs) => J::Array(xs.iter().map(value_to_json).collect()),
        lm::Value::Map(m) => J::Object(
            m.iter()
                .map(|(k, v)| (k.clone(), value_to_json(v)))
                .collect(),
        ),
    }
}

fn props_arg(j: Option<Json>) -> Result<lm::Props> {
    match j {
        None => Ok(lm::Props::new()),
        Some(Json(serde_json::Value::Null)) => Ok(lm::Props::new()),
        Some(Json(serde_json::Value::Object(m))) => {
            Ok(m.into_iter().map(|(k, v)| (k, json_to_value(v))).collect())
        }
        Some(_) => Err(NapiError::new(
            Status::InvalidArg,
            "props must be a plain object".to_string(),
        )),
    }
}

fn props_to_json(p: &lm::Props) -> Json {
    Json(serde_json::Value::Object(
        p.iter()
            .map(|(k, v)| (k.clone(), value_to_json(v)))
            .collect(),
    ))
}

fn filter_value(j: Json) -> lm::Value {
    json_to_value(j.0)
}

// ── vectors ──────────────────────────────────────────────────────────────────

type VectorArg = Either3<Vec<f64>, Float32Array, Float64Array>;

fn to_vector(v: VectorArg) -> Vec<f32> {
    match v {
        Either3::A(xs) => xs.into_iter().map(|x| x as f32).collect(),
        Either3::B(xs) => xs.as_ref().to_vec(),
        Either3::C(xs) => xs.as_ref().iter().map(|x| *x as f32).collect(),
    }
}

fn from_vector(v: Vec<f32>) -> Vec<f64> {
    v.into_iter().map(|x| x as f64).collect()
}

// ── enum-ish string args ─────────────────────────────────────────────────────

fn direction(s: &str) -> Result<lm::Direction> {
    match s {
        "out" => Ok(lm::Direction::Out),
        "in" => Ok(lm::Direction::In),
        "both" => Ok(lm::Direction::Both),
        _ => Err(NapiError::new(
            Status::InvalidArg,
            "direction must be 'out', 'in' or 'both'".to_string(),
        )),
    }
}

fn metric(s: &str) -> Result<lm::Metric> {
    match s.to_ascii_lowercase().as_str() {
        "cosine" => Ok(lm::Metric::Cosine),
        "dot" => Ok(lm::Metric::Dot),
        "l2" | "euclidean" => Ok(lm::Metric::L2),
        _ => Err(NapiError::new(
            Status::InvalidArg,
            "metric must be 'cosine', 'dot' or 'l2'".to_string(),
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

fn scoring_arg(s: Option<Either<String, Vec<f64>>>) -> Result<lm::Scoring> {
    match s {
        None => Ok(lm::Scoring::balanced()),
        Some(Either::A(name)) => match name.as_str() {
            "balanced" => Ok(lm::Scoring::balanced()),
            "semantic" => Ok(lm::Scoring::semantic()),
            "relationship" => Ok(lm::Scoring::relationship()),
            "entity" => Ok(lm::Scoring::entity()),
            _ => Err(NapiError::new(
                Status::InvalidArg,
                "scoring must be balanced|semantic|relationship|entity or [alpha, beta, gamma]"
                    .to_string(),
            )),
        },
        // [alpha, beta, gamma]
        Some(Either::B(xs)) if xs.len() == 3 => Ok(lm::Scoring {
            alpha: xs[0] as f32,
            beta: xs[1] as f32,
            gamma: xs[2] as f32,
        }),
        Some(Either::B(_)) => Err(NapiError::new(
            Status::InvalidArg,
            "scoring array must have exactly 3 numbers: [alpha, beta, gamma]".to_string(),
        )),
    }
}

fn traversal(
    hops: u32,
    dir: &str,
    labels: Option<Vec<String>>,
    max_nodes: Option<u32>,
) -> Result<lm::Traversal> {
    let mut t = lm::Traversal::default()
        .hops(hops)
        .direction(direction(dir)?);
    if let Some(l) = labels {
        t = t.labels(l);
    }
    if let Some(n) = max_nodes {
        t = t.max_nodes(n as usize);
    }
    Ok(t)
}

// ── filter ───────────────────────────────────────────────────────────────────

/// Composable node predicate: `Filter.eq("user_id", "u1").and(Filter.gte("ts", t0))`.
#[napi]
#[derive(Clone)]
pub struct Filter {
    pub(crate) f: lm::Filter,
}

#[napi]
impl Filter {
    #[napi(factory)]
    pub fn eq(key: String, value: Json) -> Filter {
        Filter {
            f: lm::Filter::Eq(key, filter_value(value)),
        }
    }

    #[napi(factory, js_name = "isIn")]
    pub fn is_in(key: String, values: Vec<Json>) -> Filter {
        let vs = values.into_iter().map(filter_value).collect();
        Filter {
            f: lm::Filter::In(key, vs),
        }
    }

    #[napi(factory)]
    pub fn gte(key: String, value: f64) -> Filter {
        Filter {
            f: lm::Filter::gte(key, value),
        }
    }

    #[napi(factory)]
    pub fn lte(key: String, value: f64) -> Filter {
        Filter {
            f: lm::Filter::lte(key, value),
        }
    }

    #[napi(factory)]
    pub fn between(key: String, lo: f64, hi: f64) -> Filter {
        Filter {
            f: lm::Filter::between(key, lo, hi),
        }
    }

    #[napi(factory)]
    pub fn exists(key: String) -> Filter {
        Filter {
            f: lm::Filter::exists(key),
        }
    }

    #[napi(factory)]
    pub fn label(label: String) -> Filter {
        Filter {
            f: lm::Filter::label(label),
        }
    }

    #[napi]
    pub fn and(&self, other: &Filter) -> Filter {
        Filter {
            f: self.f.clone().and(other.f.clone()),
        }
    }

    #[napi]
    pub fn or(&self, other: &Filter) -> Filter {
        Filter {
            f: self.f.clone().or(other.f.clone()),
        }
    }

    #[napi]
    pub fn not(&self) -> Filter {
        Filter {
            f: self.f.clone().not(),
        }
    }

    #[napi]
    #[allow(clippy::inherent_to_string)]
    pub fn to_string(&self) -> String {
        format!("Filter({:?})", self.f)
    }
}

// ── result DTOs ──────────────────────────────────────────────────────────────

#[napi(object)]
pub struct JsNode {
    pub id: f64,
    pub label: String,
    pub key: Option<String>,
    pub props: Json,
}

fn node(n: lm::Node) -> JsNode {
    JsNode {
        id: n.id.0 as f64,
        label: n.label,
        key: n.key,
        props: props_to_json(&n.props),
    }
}

#[napi(object)]
pub struct JsEdge {
    pub id: f64,
    pub src: f64,
    pub dst: f64,
    pub label: String,
    pub weight: f64,
    pub props: Json,
}

fn edge(e: lm::Edge) -> JsEdge {
    JsEdge {
        id: e.id.0 as f64,
        src: e.from.0 as f64,
        dst: e.to.0 as f64,
        label: e.label,
        weight: e.weight as f64,
        props: props_to_json(&e.props),
    }
}

#[napi(object)]
pub struct JsHit {
    pub node: f64,
    pub distance: f64,
    pub similarity: f64,
}

impl From<lm::Hit> for JsHit {
    fn from(h: lm::Hit) -> Self {
        Self {
            node: h.node.0 as f64,
            distance: h.distance as f64,
            similarity: h.similarity as f64,
        }
    }
}

#[napi(object)]
pub struct JsVisit {
    pub node: f64,
    pub hops: f64,
    pub via: Option<f64>,
    pub weight: f64,
}

impl From<lm::Visit> for JsVisit {
    fn from(v: lm::Visit) -> Self {
        Self {
            node: v.node.0 as f64,
            hops: v.hops as f64,
            via: v.via.map(|e| e.0 as f64),
            weight: v.weight as f64,
        }
    }
}

#[napi(object)]
pub struct JsScored {
    pub node: f64,
    pub score: f64,
    pub similarity: f64,
    pub hops: f64,
    pub via: Option<f64>,
    pub is_seed: bool,
}

impl From<lm::Scored> for JsScored {
    fn from(s: lm::Scored) -> Self {
        Self {
            node: s.node.0 as f64,
            score: s.score as f64,
            similarity: s.similarity as f64,
            hops: s.hops as f64,
            via: s.via.map(|e| e.0 as f64),
            is_seed: s.is_seed,
        }
    }
}

#[napi(object)]
pub struct JsSpace {
    pub name: String,
    pub dim: f64,
    pub metric: String,
    pub len: f64,
}

impl From<lm::SpaceInfo> for JsSpace {
    fn from(s: lm::SpaceInfo) -> Self {
        Self {
            name: s.name,
            dim: s.dim as f64,
            metric: metric_name(s.metric).to_string(),
            len: s.len as f64,
        }
    }
}

// ── search query helpers ─────────────────────────────────────────────────────

fn search_query<'a>(
    space: &'a str,
    v: &'a [f32],
    k: u32,
    filter: Option<lm::Filter>,
    ef: Option<u32>,
) -> lm::SearchQuery<'a> {
    let mut q = lm::SearchQuery::new(space, v).k(k as usize);
    q.filter = filter;
    q.ef = ef.map(|e| e as usize);
    q
}

#[allow(clippy::too_many_arguments)]
fn hybrid_query<'a>(
    q: lm::SearchQuery<'a>,
    hops: u32,
    dir: &str,
    labels: Option<Vec<String>>,
    max_nodes: u32,
    scoring: lm::Scoring,
    limit: u32,
) -> Result<lm::HybridQuery<'a>> {
    Ok(lm::HybridQuery::new(q)
        .expand(traversal(hops, dir, labels, Some(max_nodes))?)
        .scoring(scoring)
        .limit(limit as usize))
}

// ── transactions ─────────────────────────────────────────────────────────────

/// Read-only snapshot. Call `close()` when done (or let the GC collect it).
#[napi]
pub struct ReadTransaction {
    tx: Option<lm::ReadTx<'static>>,
}

/// Read/write transaction. Call `commit()` on success or `rollback()` to
/// discard — there is no implicit commit/rollback on drop.
#[napi]
pub struct WriteTransaction {
    tx: Option<lm::WriteTx<'static>>,
}

impl ReadTransaction {
    fn inner(&self) -> Result<&lm::ReadTx<'static>> {
        self.tx.as_ref().ok_or_else(closed)
    }
}
impl WriteTransaction {
    fn inner(&self) -> Result<&lm::WriteTx<'static>> {
        self.tx.as_ref().ok_or_else(closed)
    }
}

/// Read methods shared by both transaction types.
macro_rules! read_methods {
    ($t:ty) => {
        #[napi]
        impl $t {
            #[napi(js_name = "getNode")]
            pub fn get_node(&self, id: f64) -> Result<Option<JsNode>> {
                Ok(self.inner()?.get_node(node_id(id)?).napi_err()?.map(node))
            }

            #[napi(js_name = "getNodeByKey")]
            pub fn get_node_by_key(&self, key: String) -> Result<Option<JsNode>> {
                Ok(self.inner()?.get_node_by_key(&key).napi_err()?.map(node))
            }

            #[napi(js_name = "getEdge")]
            pub fn get_edge(&self, id: f64) -> Result<Option<JsEdge>> {
                Ok(self.inner()?.get_edge(edge_id(id)?).napi_err()?.map(edge))
            }

            #[napi(js_name = "edges")]
            pub fn edges(&self, node: f64, direction: Option<String>) -> Result<Vec<JsEdge>> {
                let dir = self::direction(direction.as_deref().unwrap_or("both"))?;
                Ok(self
                    .inner()?
                    .edges(node_id(node)?, dir)
                    .napi_err()?
                    .into_iter()
                    .map(edge)
                    .collect())
            }

            #[napi(js_name = "neighbors")]
            pub fn neighbors(&self, node: f64, direction: Option<String>) -> Result<Vec<f64>> {
                let dir = self::direction(direction.as_deref().unwrap_or("both"))?;
                Ok(self
                    .inner()?
                    .neighbors(node_id(node)?, dir)
                    .napi_err()?
                    .into_iter()
                    .map(|n| n.0 as f64)
                    .collect())
            }

            #[napi(js_name = "nodesByLabel")]
            pub fn nodes_by_label(&self, label: String) -> Result<Vec<f64>> {
                Ok(self
                    .inner()?
                    .nodes_by_label(&label)
                    .napi_err()?
                    .into_iter()
                    .map(|n| n.0 as f64)
                    .collect())
            }

            /// All nodes matching `filter`, using indexes when possible.
            #[napi(js_name = "findNodes")]
            pub fn find_nodes(&self, filter: &Filter) -> Result<Vec<JsNode>> {
                Ok(self
                    .inner()?
                    .find_nodes(&filter.f)
                    .napi_err()?
                    .into_iter()
                    .map(node)
                    .collect())
            }

            #[napi(js_name = "nodeCount")]
            pub fn node_count(&self) -> Result<f64> {
                Ok(self.inner()?.node_count().napi_err()? as f64)
            }

            #[napi(js_name = "edgeCount")]
            pub fn edge_count(&self) -> Result<f64> {
                Ok(self.inner()?.edge_count().napi_err()? as f64)
            }

            #[napi(js_name = "getVector")]
            pub fn get_vector(&self, node: f64, space: String) -> Result<Option<Vec<f64>>> {
                Ok(self
                    .inner()?
                    .get_vector(node_id(node)?, &space)
                    .napi_err()?
                    .map(from_vector))
            }

            #[napi(js_name = "spaces")]
            pub fn spaces(&self) -> Result<Vec<JsSpace>> {
                Ok(self
                    .inner()?
                    .spaces()
                    .napi_err()?
                    .into_iter()
                    .map(Into::into)
                    .collect())
            }

            #[napi(js_name = "indexes")]
            pub fn indexes(&self) -> Result<Vec<String>> {
                self.inner()?.indexes().napi_err()
            }

            /// Breadth-first expansion from `seeds`.
            #[napi(js_name = "bfs")]
            pub fn bfs(
                &self,
                seeds: Vec<f64>,
                hops: Option<u32>,
                direction: Option<String>,
                labels: Option<Vec<String>>,
                max_nodes: Option<u32>,
            ) -> Result<Vec<JsVisit>> {
                let t = traversal(
                    hops.unwrap_or(2),
                    direction.as_deref().unwrap_or("both"),
                    labels,
                    max_nodes,
                )?;
                let seeds = seeds.into_iter().map(node_id).collect::<Result<Vec<_>>>()?;
                Ok(self
                    .inner()?
                    .bfs(&seeds, &t)
                    .napi_err()?
                    .into_iter()
                    .map(Into::into)
                    .collect())
            }

            /// Close the transaction, releasing the underlying snapshot.
            #[napi(js_name = "close")]
            pub fn close(&mut self) {
                self.tx = None;
            }
        }
    };
}
read_methods!(ReadTransaction);
read_methods!(WriteTransaction);

#[napi]
impl ReadTransaction {
    /// k nearest nodes in `space`.
    #[napi(js_name = "search")]
    pub fn search(
        &self,
        space: String,
        vector: Either3<Vec<f64>, Float32Array, Float64Array>,
        k: Option<u32>,
        filter: Option<&Filter>,
        ef: Option<u32>,
    ) -> Result<Vec<JsHit>> {
        let v = to_vector(vector);
        let q = search_query(&space, &v, k.unwrap_or(10), filter.map(|f| f.f.clone()), ef);
        Ok(self
            .inner()?
            .search(&q)
            .napi_err()?
            .into_iter()
            .map(Into::into)
            .collect())
    }

    /// Vector search → graph expansion → re-ranking by
    /// `alpha*similarity + beta*proximity + gamma*node_weight`.
    #[allow(clippy::too_many_arguments)]
    #[napi(js_name = "hybridSearch")]
    pub fn hybrid_search(
        &self,
        space: String,
        vector: Either3<Vec<f64>, Float32Array, Float64Array>,
        k: Option<u32>,
        filter: Option<&Filter>,
        ef: Option<u32>,
        hops: Option<u32>,
        direction: Option<String>,
        labels: Option<Vec<String>>,
        max_nodes: Option<u32>,
        scoring: Option<Either<String, Vec<f64>>>,
        limit: Option<u32>,
    ) -> Result<Vec<JsScored>> {
        let v = to_vector(vector);
        let q = search_query(&space, &v, k.unwrap_or(10), filter.map(|f| f.f.clone()), ef);
        let h = hybrid_query(
            q,
            hops.unwrap_or(1),
            direction.as_deref().unwrap_or("both"),
            labels,
            max_nodes.unwrap_or(200),
            scoring_arg(scoring)?,
            limit.unwrap_or(20),
        )?;
        Ok(self
            .inner()?
            .hybrid_search(&h)
            .napi_err()?
            .into_iter()
            .map(Into::into)
            .collect())
    }
}

fn set_vectors(tx: &lm::WriteTx<'_>, id: lm::NodeId, vectors: Option<Object<'_>>) -> Result<()> {
    let Some(obj) = vectors else { return Ok(()) };
    for space in Object::keys(&obj)? {
        let v: VectorArg = obj.get(&space)?.ok_or_else(|| {
            NapiError::new(
                Status::InvalidArg,
                format!("vectors.{space} must be a number[] / Float32Array / Float64Array"),
            )
        })?;
        tx.set_vector(id, &space, &to_vector(v)).napi_err()?;
    }
    Ok(())
}

#[napi]
impl WriteTransaction {
    /// Insert a node; `vectors` maps space name → vector.
    #[napi(js_name = "insertNode")]
    pub fn insert_node(
        &self,
        label: String,
        props: Option<Json>,
        vectors: Option<Object<'_>>,
    ) -> Result<f64> {
        let tx = self.inner()?;
        let id = tx.insert_node(&label, props_arg(props)?).napi_err()?;
        set_vectors(tx, id, vectors)?;
        Ok(id.0 as f64)
    }

    /// Insert or replace (by unique `key`) a node; id and edges are kept.
    #[napi(js_name = "upsertNode")]
    pub fn upsert_node(
        &self,
        key: String,
        label: String,
        props: Option<Json>,
        vectors: Option<Object<'_>>,
    ) -> Result<f64> {
        let tx = self.inner()?;
        let id = tx.upsert_node(&key, &label, props_arg(props)?).napi_err()?;
        set_vectors(tx, id, vectors)?;
        Ok(id.0 as f64)
    }

    #[napi(js_name = "setNodeProps")]
    pub fn set_node_props(&self, id: f64, props: Json) -> Result<()> {
        self.inner()?
            .set_node_props(node_id(id)?, props_arg(Some(props))?)
            .napi_err()
    }

    #[napi(js_name = "mergeNodeProps")]
    pub fn merge_node_props(&self, id: f64, props: Json) -> Result<()> {
        self.inner()?
            .merge_node_props(node_id(id)?, props_arg(Some(props))?)
            .napi_err()
    }

    /// Delete a node, its edges and vectors. Returns false if it did not exist.
    #[napi(js_name = "deleteNode")]
    pub fn delete_node(&self, id: f64) -> Result<bool> {
        self.inner()?.delete_node(node_id(id)?).napi_err()
    }

    #[napi(js_name = "insertEdge")]
    pub fn insert_edge(
        &self,
        src: f64,
        dst: f64,
        label: String,
        weight: Option<f64>,
        props: Option<Json>,
    ) -> Result<f64> {
        Ok(self
            .inner()?
            .insert_edge(
                node_id(src)?,
                node_id(dst)?,
                &label,
                weight.unwrap_or(1.0) as f32,
                props_arg(props)?,
            )
            .napi_err()?
            .0 as f64)
    }

    #[napi(js_name = "setEdgeProps")]
    pub fn set_edge_props(&self, id: f64, props: Json) -> Result<()> {
        self.inner()?
            .set_edge_props(edge_id(id)?, props_arg(Some(props))?)
            .napi_err()
    }

    #[napi(js_name = "setEdgeWeight")]
    pub fn set_edge_weight(&self, id: f64, weight: f64) -> Result<()> {
        self.inner()?
            .set_edge_weight(edge_id(id)?, weight as f32)
            .napi_err()
    }

    #[napi(js_name = "deleteEdge")]
    pub fn delete_edge(&self, id: f64) -> Result<bool> {
        self.inner()?.delete_edge(edge_id(id)?).napi_err()
    }

    /// Declare a vector space (idempotent for identical dim/metric).
    #[napi(js_name = "createSpace")]
    pub fn create_space(&self, name: String, dim: f64, metric: Option<String>) -> Result<()> {
        self.inner()?
            .create_space(
                &name,
                dim as usize,
                self::metric(metric.as_deref().unwrap_or("cosine"))?,
            )
            .napi_err()
    }

    #[napi(js_name = "setVector")]
    pub fn set_vector(
        &self,
        node: f64,
        space: String,
        vector: Either3<Vec<f64>, Float32Array, Float64Array>,
    ) -> Result<()> {
        self.inner()?
            .set_vector(node_id(node)?, &space, &to_vector(vector))
            .napi_err()
    }

    #[napi(js_name = "removeVector")]
    pub fn remove_vector(&self, node: f64, space: String) -> Result<bool> {
        self.inner()?
            .remove_vector(node_id(node)?, &space)
            .napi_err()
    }

    #[napi(js_name = "createIndex")]
    pub fn create_index(&self, key: String) -> Result<()> {
        self.inner()?.create_index(&key).napi_err()
    }

    #[napi(js_name = "dropIndex")]
    pub fn drop_index(&self, key: String) -> Result<bool> {
        self.inner()?.drop_index(&key).napi_err()
    }

    #[napi(js_name = "commit")]
    pub fn commit(&mut self) -> Result<()> {
        self.tx.take().ok_or_else(closed)?.commit().napi_err()
    }

    #[napi(js_name = "rollback")]
    pub fn rollback(&mut self) -> Result<()> {
        self.tx.take().ok_or_else(closed)?.abort().napi_err()
    }
}

// ── database ─────────────────────────────────────────────────────────────────

#[napi(object)]
#[derive(Default)]
pub struct OpenOptions {
    pub graph_cache: Option<bool>,
    pub ef_search: Option<f64>,
    pub hnsw_m: Option<f64>,
    pub hnsw_ef_construction: Option<f64>,
    pub flat_search_threshold: Option<f64>,
    pub checkpoint_on_close: Option<bool>,
}

/// An open LinkingMem database file. Thread-safe at the Rust level, but
/// methods run synchronously on the JS thread (like `better-sqlite3`), so a
/// slow write blocks the event loop.
#[napi]
pub struct Database {
    db: Mutex<Option<Arc<lm::LinkDb>>>,
    path: String,
}

impl Database {
    fn handle(&self) -> Result<Arc<lm::LinkDb>> {
        self.db.lock().unwrap().clone().ok_or_else(|| {
            NapiError::new(
                Status::GenericFailure,
                "[LinkingMemError] database is closed".to_string(),
            )
        })
    }
}

#[napi]
impl Database {
    /// Open (or create) a database file.
    #[napi(constructor)]
    pub fn new(path: String, options: Option<OpenOptions>) -> Result<Self> {
        let o = options.unwrap_or_default();
        let opts = lm::Options {
            graph_cache: o.graph_cache.unwrap_or(true),
            ef_search: o.ef_search.unwrap_or(64.0) as usize,
            hnsw_m: o.hnsw_m.unwrap_or(16.0) as usize,
            hnsw_ef_construction: o.hnsw_ef_construction.unwrap_or(200.0) as usize,
            flat_search_threshold: o.flat_search_threshold.unwrap_or(2048.0) as usize,
            checkpoint_on_close: o.checkpoint_on_close.unwrap_or(true),
            ..lm::Options::default()
        };
        let db = lm::LinkDb::open_with(&path, opts).napi_err()?;
        Ok(Database {
            db: Mutex::new(Some(Arc::new(db))),
            path,
        })
    }

    #[napi(getter)]
    pub fn path(&self) -> String {
        self.path.clone()
    }

    /// Begin a read-only snapshot transaction.
    #[napi(js_name = "read")]
    pub fn read(&self) -> Result<ReadTransaction> {
        Ok(ReadTransaction {
            tx: Some(self.handle()?.begin_read_owned().napi_err()?),
        })
    }

    /// Begin a write transaction (blocks while another writer is active).
    #[napi(js_name = "write")]
    pub fn write(&self) -> Result<WriteTransaction> {
        Ok(WriteTransaction {
            tx: Some(self.handle()?.begin_write_owned().napi_err()?),
        })
    }

    /// Shortcut: `search` in a fresh snapshot.
    #[napi(js_name = "search")]
    pub fn search(
        &self,
        space: String,
        vector: Either3<Vec<f64>, Float32Array, Float64Array>,
        k: Option<u32>,
        filter: Option<&Filter>,
        ef: Option<u32>,
    ) -> Result<Vec<JsHit>> {
        let db = self.handle()?;
        let v = to_vector(vector);
        let rx = db.begin_read().napi_err()?;
        let q = search_query(&space, &v, k.unwrap_or(10), filter.map(|f| f.f.clone()), ef);
        Ok(rx
            .search(&q)
            .napi_err()?
            .into_iter()
            .map(Into::into)
            .collect())
    }

    /// Shortcut: `hybridSearch` in a fresh snapshot.
    #[allow(clippy::too_many_arguments)]
    #[napi(js_name = "hybridSearch")]
    pub fn hybrid_search(
        &self,
        space: String,
        vector: Either3<Vec<f64>, Float32Array, Float64Array>,
        k: Option<u32>,
        filter: Option<&Filter>,
        ef: Option<u32>,
        hops: Option<u32>,
        direction: Option<String>,
        labels: Option<Vec<String>>,
        max_nodes: Option<u32>,
        scoring: Option<Either<String, Vec<f64>>>,
        limit: Option<u32>,
    ) -> Result<Vec<JsScored>> {
        let db = self.handle()?;
        let v = to_vector(vector);
        let rx = db.begin_read().napi_err()?;
        let q = search_query(&space, &v, k.unwrap_or(10), filter.map(|f| f.f.clone()), ef);
        let h = hybrid_query(
            q,
            hops.unwrap_or(1),
            direction.as_deref().unwrap_or("both"),
            labels,
            max_nodes.unwrap_or(200),
            scoring_arg(scoring)?,
            limit.unwrap_or(20),
        )?;
        Ok(rx
            .hybrid_search(&h)
            .napi_err()?
            .into_iter()
            .map(Into::into)
            .collect())
    }

    /// Persist vector indexes now (also done automatically on close).
    #[napi(js_name = "checkpoint")]
    pub fn checkpoint(&self) -> Result<()> {
        self.handle()?.checkpoint().napi_err()
    }

    /// Close the database. Transactions still open keep the file open until
    /// they are closed too.
    #[napi(js_name = "close")]
    pub fn close(&self) {
        self.db.lock().unwrap().take();
    }

    #[napi(js_name = "toString")]
    #[allow(clippy::inherent_to_string)]
    pub fn to_string(&self) -> String {
        let state = if self.db.lock().unwrap().is_some() {
            "open"
        } else {
            "closed"
        };
        format!("Database({:?}, {state})", self.path)
    }
}

#[napi]
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
