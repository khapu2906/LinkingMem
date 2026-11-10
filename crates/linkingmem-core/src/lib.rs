//! # linkingmem-core
//!
//! Embedded vector + graph database — "SQLite for vector + graph".
//! Single file, ACID transactions, no server, no model dependencies:
//! callers supply vectors, the engine stores, indexes and traverses them.
//!
//! ```no_run
//! use linkingmem_core::{props, Direction, LinkDb};
//!
//! let db = LinkDb::open("agent.lmem")?;
//! let tx = db.begin_write()?;
//! let alice = tx.upsert_node("person:alice", "person", props! { "name" => "Alice" })?;
//! let acme = tx.upsert_node("org:acme", "org", props! { "name" => "Acme" })?;
//! tx.insert_edge(alice, acme, "works_at", 1.0, props! { "since" => 2018 })?;
//! tx.commit()?;
//!
//! let rx = db.begin_read()?;
//! assert_eq!(rx.neighbors(alice, Direction::Out)?, vec![acme]);
//! # Ok::<(), linkingmem_core::Error>(())
//! ```

mod db;
mod error;
mod filter;
mod graph;
mod index;
mod model;
mod schema;
mod search;
mod value;
mod vector;

pub use db::{LinkDb, Options, ReadTx, WriteTx};
pub use error::{Error, Result};
pub use filter::Filter;
pub use graph::{Traversal, Visit};
pub use model::{Direction, Edge, EdgeId, Node, NodeId};
pub use schema::FORMAT_VERSION;
pub use search::{Hit, HybridQuery, Scored, Scoring, SearchQuery};
pub use value::{Props, Value};
pub use vector::{Metric, SpaceInfo};
