---
layout: home

hero:
  name: LinkingMem
  text: Graph-native RAG Engine
  tagline: Rust + Python engine unifying vector search, graph traversal, and LLM reasoning in a single pipeline — Query → Embed → HNSW → BFS → Score → LLM answer.
  image:
    src: https://github.com/khapu2906/LinkingMem/blob/main/assets/logo.png?raw=true
    alt: LinkingMem
  actions:
    - theme: brand
      text: System Design
      link: /SYSTEM_DESIGN
    - theme: alt
      text: API Reference
      link: /API_REFERENCE
    - theme: alt
      text: View on GitHub
      link: https://github.com/khapu2906/LinkingMem

features:
  - title: Hybrid Vector + Graph
    details: CSR graph and HNSW vector index share one pipeline — no separate vector database, no Neo4j + Qdrant split.
  - title: Multimodal
    details: Text and image nodes share the same vector space. Query by text, by image URL, or both — caption or CLIP embedding backends.
  - title: Multi-hop Reasoning
    details: The LLM can request additional graph expansion iteratively via /query/multihop before producing a final answer.
  - title: Any LLM Provider
    details: OpenAI-compatible client works with OpenAI, Ollama, Gemini compat, Groq, LM Studio, vLLM — just point OPENAI_BASE_URL.
  - title: Production-minded
    details: Delta store + WAL crash recovery, hot-swap graph merge, Prometheus metrics, per-key rate limiting, distributed ingest.
  - title: Bring Your Own Plugin
    details: The engine speaks a plain HTTP/Unix-socket plugin interface — swap in a custom embed/extract/generate server in any language.
---

<div align="center" style="margin-top: 2rem">
  <a href="https://www.producthunt.com/products/linkingmem-graph-native-rag-engine?embed=true&utm_source=badge-featured&utm_medium=badge&utm_campaign=badge-linkingmem-v0-3-0" target="_blank" rel="noopener noreferrer">
    <img alt="LinkingMem - v0.3.0 - LinkingMem — Graph-native RAG Engine | Product Hunt" width="250" height="54" src="https://api.producthunt.com/widgets/embed-image/v1/featured.svg?post_id=1187174&theme=light&t=1783231526996">
  </a>
</div>

