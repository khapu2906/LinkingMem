"""Embedders turn text into vectors. `linkingmem` (the database SDK) never
embeds; this is the only place models are involved.

Any object with ``name``, ``dim`` and ``embed(texts)`` works. If it also has
``embed_query(texts)``, that is used for recall queries (useful for models with
separate query / document encodings).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

Vector = Sequence[float]


@runtime_checkable
class Embedder(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> Sequence[Vector]: ...


def embed_query(embedder: Embedder, texts: Sequence[str]) -> Sequence[Vector]:
    fn = getattr(embedder, "embed_query", None)
    return fn(texts) if callable(fn) else embedder.embed(texts)


class FunctionEmbedder:
    """Wrap a plain function ``fn(list[str]) -> list[vector]``."""

    def __init__(
        self,
        fn: Callable[[list[str]], Sequence[Vector]],
        dim: int,
        name: str = "custom",
        query_fn: Callable[[list[str]], Sequence[Vector]] | None = None,
    ) -> None:
        self._fn, self._query_fn = fn, query_fn
        self._dim, self._name = dim, name

    @property
    def name(self) -> str:
        return self._name

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: Sequence[str]) -> Sequence[Vector]:
        return self._fn(list(texts))

    def embed_query(self, texts: Sequence[str]) -> Sequence[Vector]:
        return (self._query_fn or self._fn)(list(texts))


class _ProbedDim:
    """Mixin: discover the output dimension by embedding one probe string."""

    _dim: int | None = None

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = len(self.embed(["dimension probe"])[0])  # type: ignore[attr-defined]
        return self._dim


class SentenceTransformerEmbedder:
    """Local embeddings via `sentence-transformers` (``pip install 'linkingmem-agent[local]'``).

    Defaults to ``paraphrase-multilingual-MiniLM-L12-v2`` (384-d, ~470 MB, 50+
    languages incl. Vietnamese): on the bilingual scenario set it reaches
    recall@1 0.90 (en) / 0.85 (vi), where the English-only ``BAAI/bge-small-en-v1.5``
    drops to 0.25 on Vietnamese. For English-only workloads bge-small is stronger
    (LoCoMo evidence R@10 0.581 vs 0.511) — pass it explicitly
    (docs/plan/benchmark.md).
    """

    def __init__(
        self,
        model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        *,
        device: str | None = None,
        batch_size: int = 32,
        query_prompt: str | None = None,
        **kwargs: Any,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover - depends on optional extra
            raise ImportError(
                "SentenceTransformerEmbedder needs the 'local' extra: "
                "pip install 'linkingmem-agent[local]' — or pass embedder=... to Memory"
            ) from e
        self._model = SentenceTransformer(model, device=device, **kwargs)
        self._model_name = model
        self._batch_size = batch_size
        self._query_prompt = query_prompt
        get_dim = getattr(self._model, "get_embedding_dimension", None) or getattr(
            self._model, "get_sentence_embedding_dimension"
        )
        self._dim = int(get_dim())

    @property
    def name(self) -> str:
        return f"sentence-transformers:{self._model_name}"

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: Sequence[str]) -> Sequence[Vector]:
        return self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def embed_query(self, texts: Sequence[str]) -> Sequence[Vector]:
        if not self._query_prompt:
            return self.embed(texts)
        return self._model.encode(
            list(texts),
            prompt=self._query_prompt,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )


class OpenAIEmbedder(_ProbedDim):
    """OpenAI embeddings (``pip install 'linkingmem-agent[openai]'``; uses ``OPENAI_API_KEY``)."""

    _KNOWN = {"text-embedding-3-small": 1536, "text-embedding-3-large": 3072, "text-embedding-ada-002": 1536}

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        *,
        dimensions: int | None = None,
        client: Any = None,
        batch_size: int = 256,
    ) -> None:
        if client is None:
            try:
                import openai
            except ImportError as e:  # pragma: no cover
                raise ImportError("OpenAIEmbedder needs: pip install 'linkingmem-agent[openai]'") from e
            client = openai.OpenAI()
        self._client, self._model = client, model
        self._dimensions, self._batch_size = dimensions, batch_size
        self._dim = dimensions or self._KNOWN.get(model)

    @property
    def name(self) -> str:
        return f"openai:{self._model}" + (f":{self._dimensions}" if self._dimensions else "")

    def embed(self, texts: Sequence[str]) -> Sequence[Vector]:
        out: list[Vector] = []
        extra = {"dimensions": self._dimensions} if self._dimensions else {}
        texts = list(texts)
        for i in range(0, len(texts), self._batch_size):
            resp = self._client.embeddings.create(model=self._model, input=texts[i : i + self._batch_size], **extra)
            out.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
        return out


class VoyageEmbedder(_ProbedDim):
    """Voyage AI embeddings (``pip install 'linkingmem-agent[voyage]'``; uses ``VOYAGE_API_KEY``).

    Uses ``input_type="document"`` for stored memories and ``"query"`` for recall.
    """

    def __init__(
        self,
        model: str,
        *,
        output_dimension: int | None = None,
        client: Any = None,
        batch_size: int = 128,
    ) -> None:
        if client is None:
            try:
                import voyageai
            except ImportError as e:  # pragma: no cover
                raise ImportError("VoyageEmbedder needs: pip install 'linkingmem-agent[voyage]'") from e
            client = voyageai.Client()
        self._client, self._model = client, model
        self._output_dimension, self._batch_size = output_dimension, batch_size
        self._dim = output_dimension

    @property
    def name(self) -> str:
        return f"voyage:{self._model}" + (f":{self._output_dimension}" if self._output_dimension else "")

    def _embed(self, texts: Sequence[str], input_type: str) -> Sequence[Vector]:
        out: list[Vector] = []
        extra = {"output_dimension": self._output_dimension} if self._output_dimension else {}
        texts = list(texts)
        for i in range(0, len(texts), self._batch_size):
            r = self._client.embed(texts[i : i + self._batch_size], model=self._model, input_type=input_type, **extra)
            out.extend(r.embeddings)
        return out

    def embed(self, texts: Sequence[str]) -> Sequence[Vector]:
        return self._embed(texts, "document")

    def embed_query(self, texts: Sequence[str]) -> Sequence[Vector]:
        return self._embed(texts, "query")


def default_embedder() -> Embedder:
    """Local SentenceTransformers model; requires the ``[local]`` extra."""
    return SentenceTransformerEmbedder()
