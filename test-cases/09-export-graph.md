# Test Case: `GET`/`POST /export/graph`

Export the full graph (base CSR + pending delta) as JSON or NDJSON. Nodes/edges
reference each other by **name**, not numeric ID (self-contained file, no
`external_id` either — see the round-trip data-loss note in
[`docs/plan/data-model-fields-and-foreign-keys.md`](../docs/plan/data-model-fields-and-foreign-keys.md) §5).

## TC-9.1 — `GET /export/graph` (default JSON format)

```bash
curl -s -D - "http://localhost:8000/export/graph?format=json" -o /tmp/export.json
python3 -m json.tool /tmp/export.json | head -20
```

**Response headers — `200 OK`**
```
content-type: application/json
content-disposition: attachment; filename="graph_export.json"
```

**Body** (truncated)
```json
{
  "version": "1",
  "exported_at": "2026-07-03T11:00:52Z",
  "stats": { "nodes": 7, "edges": 6 },
  "nodes": [
    {
      "name": "Ant photo",
      "node_type": "Image",
      "props": { "subject": "insect" },
      "full_context": "A macro photo of a carpenter ant",
      "image_url": "https://upload.wikimedia.org/wikipedia/commons/a/a7/Camponotus_flavomarginatus_ant.jpg"
    }
  ]
}
```

**Assertions**
- No `id` or `external_id` field on exported nodes — confirmed by direct inspection. Only `name`/`node_type`/`props`/`full_context`/`embed_context`/`image_url`.
- `Content-Disposition: attachment` — browsers will download this as a file rather than render it inline; if your client needs the raw body without triggering a download prompt, that's expected server behavior, not a bug to route around client-side.
- `stats.nodes`/`stats.edges` in the export body reflects the **live count at export time** (base graph + any un-merged delta) — confirmed by exporting immediately after an `/ingest/text` call without merging first, which showed the pending delta entities included in the count.

## TC-9.2 — `GET /export/graph?format=ndjson`

```bash
curl -s "http://localhost:8000/export/graph?format=ndjson" | head -5
```

**Response** (one JSON object per line, `type` discriminates)
```
{"type":"meta","version":"1","exported_at":"2026-07-03T11:01:01Z","nodes":7,"edges":6}
{"type":"node","name":"Ant photo","node_type":"Image","props":{"subject":"insect"},"full_context":"A macro photo of a carpenter ant","image_url":"https://upload.wikimedia.org/wikipedia/commons/a/a7/Camponotus_flavomarginatus_ant.jpg"}
{"type":"node","name":"Cat photo","node_type":"Image","props":{"subject":"cat"},"full_context":"A photo of a domestic cat","image_url":"https://upload.wikimedia.org/wikipedia/commons/thumb/4/4d/Cat_November_2010-1a.jpg/960px-Cat_November_2010-1a.jpg"}
{"type":"node","name":"Alice","node_type":"Person","props":{"role":"CEO"},"full_context":"Alice is the CEO of Acme Corp, overseeing strategy and operations since 2018.","embed_context":"Alice, CEO at Acme Corp"}
```

**Assertion**: content-type is `application/x-ndjson`, and this format is streamable line-by-line (useful for very large graphs where loading the whole JSON array into memory client-side is undesirable).

## TC-9.3 — `POST /export/graph` (format in body instead of query param)

```bash
curl -s -w "\n%{http_code}" -X POST http://localhost:8000/export/graph \
  -H "Content-Type: application/json" -d '{"format": "json"}' -o /tmp/export_post.json
```

**Assertion**: `200 OK`, identical body/headers to TC-9.1 for the same graph state — this is purely a convenience for clients that prefer POST (e.g. to avoid query-string length limits or to add filters in the future per the handler's own doc comment).

## TC-9.4 — Invalid `format` value

```bash
curl -s "http://localhost:8000/export/graph?format=xml" -o /tmp/export_xml.json -w "\n%{http_code}\n"
```

**Expected**: falls back to JSON format silently (`match params.format.as_str() { "ndjson" => ..., _ => export_json(...) }` in `core/src/api/handlers/export.rs` — any value other than exactly `"ndjson"` defaults to JSON, no validation error). Worth confirming if strict format validation matters for your integration.
