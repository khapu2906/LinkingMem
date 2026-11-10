use crate::model::{EdgeId, NodeId};

pub type Result<T, E = Error> = std::result::Result<T, E>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("storage error: {0}")]
    Storage(#[from] redb::Error),

    #[error("node {0} not found")]
    NodeNotFound(NodeId),

    #[error("edge {0} not found")]
    EdgeNotFound(EdgeId),

    #[error("corrupt record: {0}")]
    Corrupt(String),

    #[error("encode error: {0}")]
    Encode(String),

    #[error("vector space '{0}' not found")]
    SpaceNotFound(String),

    #[error("vector space '{0}' already exists with a different dim/metric")]
    SpaceConflict(String),

    #[error("vector has {got} dimensions, space expects {expected}")]
    DimensionMismatch { expected: usize, got: usize },

    #[error("invalid vector: {0}")]
    InvalidVector(&'static str),

    #[error("unsupported file format version {found} (this build supports {supported})")]
    FormatVersion { found: u64, supported: u64 },
}

macro_rules! from_redb {
    ($($t:ty),*) => {$(
        impl From<$t> for Error {
            fn from(e: $t) -> Self { Error::Storage(e.into()) }
        }
    )*};
}
from_redb!(
    redb::DatabaseError,
    redb::TransactionError,
    redb::TableError,
    redb::StorageError,
    redb::CommitError,
    redb::CompactionError
);
