# Test Case: `POST /ingest/json`

Pre-structured entities + relations, no LLM extraction. Supports image nodes
via `image_url` (routed to `/embed/image` instead of `/embed/text`).

## TC-8.1 — Happy path: mixed image + text entities with relations

```bash
curl -s -X POST http://localhost:8000/ingest/json \
  -H "Content-Type: application/json" \
  -d '{
    "entities": [
      {"id": "e1", "name": "Alice", "type": "Person", "props": {"role": "CEO"}, "full_context": "Alice is the CEO of Acme Corp, overseeing strategy and operations since 2018.", "embed_context": "Alice, CEO at Acme Corp"},
      {"id": "e2", "name": "Bob", "type": "Person", "props": {"role": "CTO"}, "full_context": "Bob is the CTO of Acme Corp, leading the engineering team since 2019.", "embed_context": "Bob, CTO at Acme Corp"},
      {"id": "e3", "name": "Acme Corp", "type": "Company", "props": {"industry": "technology"}, "full_context": "Acme Corp is a technology company based in Silicon Valley, founded in 2010.", "embed_context": "Acme Corp, Silicon Valley tech company"}
    ],
    "relations": [
      {"from": "e1", "to": "e3", "type": "works_at", "weight": 1.0, "full_context": "Alice has worked at Acme Corp as CEO since 2018.", "embed_context": "Alice is CEO at Acme Corp"},
      {"from": "e2", "to": "e3", "type": "works_at", "weight": 1.0, "full_context": "Bob has worked at Acme Corp as CTO since 2019.", "embed_context": "Bob is CTO at Acme Corp"},
      {"from": "e1", "to": "e2", "type": "manages", "weight": 0.8, "full_context": "Alice manages Bob as part of the executive team.", "embed_context": "Alice manages Bob"}
    ]
  }'
```

**Response — `200 OK`**
```json
{"ingested":3,"new_nodes":3,"resolved":0,"delta_size":8,"merge_triggered":false}
```

`delta_size: 8` = 3 nodes + 3 edges pending, plus edge/node embedding vector entries counted in the same buffer — exact accounting is internal, don't assert on it, only that it's `> 0` after a successful ingest.

## TC-8.2 — Image entity via `image_url`

```bash
curl -s -X POST http://localhost:8000/ingest/json \
  -H "Content-Type: application/json" \
  -d '{
    "entities": [
      {"id": "img_ant", "name": "Ant photo", "type": "Image", "props": {"subject": "insect"}, "full_context": "A macro photo of a carpenter ant", "image_url": "https://upload.wikimedia.org/wikipedia/commons/a/a7/Camponotus_flavomarginatus_ant.jpg"}
    ],
    "relations": []
  }'
```

**Response — `200 OK`**
```json
{"ingested":1,"new_nodes":1,"resolved":0,"delta_size":1,"merge_triggered":false}
```

Confirm the resulting node actually got a real CLIP embedding (not a zero vector) by querying it back — see [04-query-image.md](04-query-image.md) TC-4.1, which shows `vector_sim: 1.0` for the exact same image, proving the embedding round-trips correctly.

## TC-8.3 — Missing recommended fields (no hard per-field validation)

```bash
curl -s -X POST http://localhost:8000/ingest/json \
  -H "Content-Type: application/json" \
  -d '{"entities": [{"id": "e99"}], "relations": []}'
```

**Response — `200 OK`**
```json
{"ingested":1,"new_nodes":1,"resolved":0,"delta_size":4,"merge_triggered":false}
```
Confirmed: the entity is accepted despite having no `name`/`type`/`props`/`full_context` — silently defaults (`name` → `""`, `type` → `"Entity"`, `props` → `null`). `entities`/`relations` are parsed as loose JSON (`serde_json::Value`), not strictly validated per-field. See [`docs/API_REFERENCE.md`](../docs/API_REFERENCE.md) `/ingest/json` section for the full list of silent fallbacks. **If you rely on the API rejecting malformed entities, add client-side validation — the server won't do it for you.**

## TC-8.4 — Empty `entities` array (real behavior differs from `/ingest/text`!)

```bash
curl -s -w "\n%{http_code}" -X POST http://localhost:8000/ingest/json \
  -H "Content-Type: application/json" -d '{"entities": [], "relations": []}'
```

**Response — `400 Bad Request`**
```
entities: entities must have 1–10k items
```

**Notable asymmetry**: unlike `/ingest/text` (TC-7.3 in [07-ingest-text.md](07-ingest-text.md)), where an extraction yielding zero entities is accepted with `200 OK` and a `"no entities found"` message, `/ingest/json`'s `entities` field has a hard `#[validate(length(min = 1, max = 10_000))]` constraint and rejects an empty array outright with `400` before the handler's own "no entities" early-return path (`core/src/api/handlers/ingest.rs:261-270`) is ever reached. That early-return code is effectively **dead for this specific case** — it would only trigger if `entities` were non-empty at the DTO level but produced zero parsed nodes some other way (e.g. all entities failing to parse), which is worth a closer look if that early-return's `message: "no entities"` is depended on anywhere.
