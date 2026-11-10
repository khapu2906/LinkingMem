"""linkingmem-agent — long-term memory for AI agents, embedded in a single file.

Built on the `linkingmem` database SDK (vector + graph, no server).

    >>> from linkingmem_agent import Memory
    >>> mem = Memory("agent.lmem", user_id="u1")          # local embedder: pip install 'linkingmem-agent[local]'
    >>> mem.remember("User prefers black coffee", entities=["coffee"])
    >>> mem.recall("what does the user drink?")
"""

from .embedders import (
    Embedder,
    FunctionEmbedder,
    OpenAIEmbedder,
    SentenceTransformerEmbedder,
    VoyageEmbedder,
    default_embedder,
)
from .memory import EmbedderMismatchError, Memory, MemoryItem

__version__ = "0.1.0"

__all__ = [
    "Memory",
    "MemoryItem",
    "EmbedderMismatchError",
    "Embedder",
    "FunctionEmbedder",
    "SentenceTransformerEmbedder",
    "OpenAIEmbedder",
    "VoyageEmbedder",
    "default_embedder",
    "__version__",
]
