"""linkingmem-agent — long-term memory for AI agents, embedded in a single file.

Built on the `linkingmem` database SDK (vector + graph, no server).

    >>> from linkingmem_agent import Memory
    >>> mem = Memory("agent.lmem", user_id="u1")          # local embedder: pip install 'linkingmem-agent[local]'
    >>> mem.remember("User prefers black coffee", entities=["coffee"])
    >>> mem.recall("what does the user drink?")

With an LLM, ``mem.learn(chat)`` extracts facts and supersedes outdated ones.
"""

from .embedders import (
    Embedder,
    FunctionEmbedder,
    OpenAIEmbedder,
    SentenceTransformerEmbedder,
    VoyageEmbedder,
    default_embedder,
)
from .learning import Fact, LearnResult
from .llms import LLM, AnthropicLLM, FunctionLLM, OpenAICompatibleLLM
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
    "LLM",
    "FunctionLLM",
    "OpenAICompatibleLLM",
    "AnthropicLLM",
    "Fact",
    "LearnResult",
    "__version__",
]
