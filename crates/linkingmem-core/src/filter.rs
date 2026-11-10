//! Property / label predicates used by vector search and hybrid retrieval.

use crate::model::Node;
use crate::value::Value;

/// A predicate over a node's label and props.
///
/// ```
/// use linkingmem_core::Filter;
/// let f = Filter::eq("user_id", "u1").and(Filter::gte("ts", 1_700_000_000));
/// ```
#[derive(Debug, Clone, PartialEq)]
pub enum Filter {
    Label(String),
    Eq(String, Value),
    In(String, Vec<Value>),
    /// Numeric range on an Int/Float prop, bounds inclusive.
    Range {
        key: String,
        min: Option<f64>,
        max: Option<f64>,
    },
    Exists(String),
    And(Vec<Filter>),
    Or(Vec<Filter>),
    Not(Box<Filter>),
}

impl Filter {
    pub fn label(l: impl Into<String>) -> Self {
        Filter::Label(l.into())
    }
    pub fn eq(k: impl Into<String>, v: impl Into<Value>) -> Self {
        Filter::Eq(k.into(), v.into())
    }
    pub fn is_in<V: Into<Value>>(k: impl Into<String>, vs: impl IntoIterator<Item = V>) -> Self {
        Filter::In(k.into(), vs.into_iter().map(Into::into).collect())
    }
    pub fn gte(k: impl Into<String>, v: impl Into<f64>) -> Self {
        Filter::Range {
            key: k.into(),
            min: Some(v.into()),
            max: None,
        }
    }
    pub fn lte(k: impl Into<String>, v: impl Into<f64>) -> Self {
        Filter::Range {
            key: k.into(),
            min: None,
            max: Some(v.into()),
        }
    }
    pub fn between(k: impl Into<String>, lo: impl Into<f64>, hi: impl Into<f64>) -> Self {
        Filter::Range {
            key: k.into(),
            min: Some(lo.into()),
            max: Some(hi.into()),
        }
    }
    pub fn exists(k: impl Into<String>) -> Self {
        Filter::Exists(k.into())
    }
    pub fn and(self, other: Filter) -> Self {
        match self {
            Filter::And(mut v) => {
                v.push(other);
                Filter::And(v)
            }
            f => Filter::And(vec![f, other]),
        }
    }
    pub fn or(self, other: Filter) -> Self {
        match self {
            Filter::Or(mut v) => {
                v.push(other);
                Filter::Or(v)
            }
            f => Filter::Or(vec![f, other]),
        }
    }
    #[allow(clippy::should_implement_trait)]
    pub fn not(self) -> Self {
        Filter::Not(Box::new(self))
    }

    pub fn matches(&self, n: &Node) -> bool {
        match self {
            Filter::Label(l) => &n.label == l,
            Filter::Eq(k, v) => n.props.get(k).is_some_and(|x| loose_eq(x, v)),
            Filter::In(k, vs) => n
                .props
                .get(k)
                .is_some_and(|x| vs.iter().any(|v| loose_eq(x, v))),
            Filter::Range { key, min, max } => match n.props.get(key).and_then(Value::as_f64) {
                Some(x) => min.is_none_or(|m| x >= m) && max.is_none_or(|m| x <= m),
                None => false,
            },
            Filter::Exists(k) => n.props.get(k).is_some_and(|v| !v.is_null()),
            Filter::And(fs) => fs.iter().all(|f| f.matches(n)),
            Filter::Or(fs) => fs.iter().any(|f| f.matches(n)),
            Filter::Not(f) => !f.matches(n),
        }
    }
}

/// Equality that treats Int and Float with the same numeric value as equal.
fn loose_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Int(x), Value::Float(y)) | (Value::Float(y), Value::Int(x)) => (*x as f64) == *y,
        _ => a == b,
    }
}
