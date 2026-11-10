"""LinkingMem — embedded vector + graph database.

    >>> import linkingmem as lm
    >>> db = lm.open("agent.lmem")
    >>> with db.write() as tx:
    ...     tx.create_space("text", 3)
    ...     a = tx.insert_node("memory", {"text": "likes coffee"}, vectors={"text": [1, 0, 0]})
    >>> db.search("text", [1, 0, 0], k=1)[0].node == a
    True
"""

from ._native import (
    ConflictError,
    Database,
    Edge,
    Filter,
    Hit,
    InvalidVectorError,
    LinkingMemError,
    Node,
    NotFoundError,
    ReadTransaction,
    Scored,
    Space,
    TransactionClosedError,
    Visit,
    WriteTransaction,
    __version__,
    open,
)

__all__ = [
    "open",
    "Database",
    "ReadTransaction",
    "WriteTransaction",
    "Filter",
    "Node",
    "Edge",
    "Hit",
    "Visit",
    "Scored",
    "Space",
    "LinkingMemError",
    "NotFoundError",
    "ConflictError",
    "InvalidVectorError",
    "TransactionClosedError",
    "__version__",
]
