# Test Case: `POST /ingest/text`

Raw text → LLM entity extraction → entity resolution → delta buffer.

## TC-7.1 — Happy path: new entity + relations extracted, one entity resolved

```bash
curl -s -X POST http://localhost:8000/ingest/text \
  -H "Content-Type: application/json" \
  -d '{"text": "Carol is a Senior Engineer at Acme Corp, reporting to Bob."}'
```

**Response — `200 OK`**
```json
{"ingested":3,"new_nodes":2,"resolved":1,"delta_size":5,"merge_triggered":false}
```

**Real behavior observed**: the LLM extracted 3 entities from the sentence (Carol, and re-extracted "Acme Corp"/"Bob" as part of the relation context), of which **1 resolved** to an existing node via embedding similarity (≥ 0.92 threshold) and **2 were genuinely new**. Which 2 are "new" isn't fully deterministic — LLM extraction phrasing can vary between runs, occasionally producing a near-duplicate node (e.g. a second "Acme Corp" node) if its regenerated `embed_context` phrasing happens to fall just under the resolution threshold against the existing one. This is expected behavior of embedding-based resolution — see [`docs/API_REFERENCE.md`](../docs/API_REFERENCE.md) Entity Resolution section — not a bug, but worth knowing: **re-running ingestion of near-duplicate facts is not guaranteed to always dedupe.**

## TC-7.2 — Empty text

```bash
curl -s -w "\n%{http_code}" -X POST http://localhost:8000/ingest/text \
  -H "Content-Type: application/json" -d '{"text": ""}'
```

**Response — `400 Bad Request`**
```
text: text must be 1–100k characters
```
(Note: the actual configured max is 100,000 characters, not the 4,096 figure that appears in some hand-written docs/examples — this was captured directly from the validator's error message.)

## TC-7.3 — Text with no extractable entities

```bash
curl -s -X POST http://localhost:8000/ingest/text \
  -H "Content-Type: application/json" -d '{"text": "asdkjaslkdj random gibberish text"}'
```

**Response — `200 OK`**
```json
{"ingested":0,"new_nodes":0,"resolved":0,"delta_size":0,"merge_triggered":false,"message":"no entities found"}
```
Confirms an empty extraction result is valid, not an error — and the `message` field (undocumented in some older API reference drafts, added for exactly this case) explains why.

## TC-7.4 — Custom `resolution` override

```bash
curl -s -X POST http://localhost:8000/ingest/text \
  -H "Content-Type: application/json" \
  -d '{"text": "Frank works at Acme Corp.", "resolution": {"mode": "none"}}'
```

**Response — `200 OK`**
```json
{"ingested":2,"new_nodes":2,"resolved":0,"delta_size":3,"merge_triggered":false}
```
Confirmed: with `resolution.mode: "none"`, **both** extracted entities (Frank, and a re-extracted "Acme Corp") became new nodes — `resolved: 0` even though "Acme Corp" already exists in the graph under a different node. This is the expected trade-off of disabling resolution: you get guaranteed-fast ingestion with no similarity search, at the cost of likely duplicate nodes for anything mentioned across multiple ingest calls.
