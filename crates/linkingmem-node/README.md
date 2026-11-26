# linkingmem (Node.js)

Embedded vector + graph database — "SQLite for vector + graph". Single file,
ACID transactions, no server, no model dependencies: you supply vectors, the
engine stores, indexes and traverses them.

```js
const { Database, Filter } = require("linkingmem");

const db = new Database("agent.lmem");

const tx = db.write();
tx.createSpace("text", 4, "cosine");
const alice = tx.insertNode("person", { name: "Alice" }, { text: [1, 0, 0, 0] });
const acme = tx.upsertNode("org:acme", "org", { name: "Acme" });
tx.insertEdge(alice, acme, "works_at", 1.0, { since: 2018 });
tx.commit();

const rx = db.read();
console.log(rx.neighbors(alice, "out")); // [acme]
console.log(rx.search("text", [1, 0, 0, 0], 5, Filter.eq("name", "Alice")));
rx.close();
db.close();
```

## Concepts

- **Synchronous, like `better-sqlite3`.** No implicit commit/rollback on drop
  (JS has no `with`/RAII) — call `tx.commit()` or `tx.rollback()` yourself.
- **Ids are plain numbers.** Node/edge ids, weights, scores and similarities
  all cross the boundary as a JS `number` (exact up to 2^53-1 — far beyond any
  realistic node/edge count).
- **Props are plain objects.** `null` / `boolean` / `number` / `string` /
  array / object, recursively (the `Json` TS type). Raw bytes are **not**
  supported as a prop value in this binding (there is no JSON equivalent) —
  use the Python or Rust binding if you need that.
- **Vectors** accept a plain `number[]`, `Float32Array` or `Float64Array`.
- **`Filter`** is composable: `Filter.eq("user_id", "u1").and(Filter.gte("ts", t0))`.

## Develop

```sh
npm install
npm run build   # napi build --platform --release
npm test
```

`npm run build:debug` builds an unoptimized binary faster, for iterating on
the Rust side. Only the host platform is built locally — CI builds macOS and
Linux; per-platform prebuilt binaries for publishing are a follow-up (see
`docs/plan/v2-architecture.md`, Phase 7 notes).
