"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const { Database, Filter } = require("../index.js");

function tmpPath() {
  return path.join(fs.mkdtempSync(path.join(os.tmpdir(), "lm-")), "test.lmem");
}

test("graph: insert, get, neighbors, edges", () => {
  const db = new Database(tmpPath());
  const tx = db.write();
  const alice = tx.insertNode("person", { name: "Alice", age: 30 });
  const acme = tx.upsertNode("org:acme", "org", { name: "Acme" });
  tx.insertEdge(alice, acme, "works_at", 1.0, { since: 2018 });
  tx.commit();

  const rx = db.read();
  const node = rx.getNode(alice);
  assert.equal(node.label, "person");
  assert.equal(node.props.name, "Alice");
  assert.equal(node.props.age, 30);

  assert.deepEqual(rx.neighbors(alice, "out"), [acme]);
  const edges = rx.edges(alice, "out");
  assert.equal(edges.length, 1);
  assert.equal(edges[0].label, "works_at");
  assert.equal(edges[0].props.since, 2018);

  const byKey = rx.getNodeByKey("org:acme");
  assert.equal(byKey.id, acme);
  rx.close();
  db.close();
});

test("write transaction: rollback discards changes", () => {
  const db = new Database(tmpPath());
  const tx = db.write();
  const id = tx.insertNode("thing", { x: 1 });
  tx.rollback();

  const rx = db.read();
  assert.equal(rx.getNode(id), null);
  assert.equal(rx.nodeCount(), 0);
  rx.close();
  db.close();
});

test("vector search + filter", () => {
  const db = new Database(tmpPath());
  const tx = db.write();
  tx.createSpace("text", 4, "cosine");
  const a = tx.insertNode("memory", { user_id: "u1" }, { text: [1, 0, 0, 0] });
  const b = tx.insertNode("memory", { user_id: "u1" }, { text: [0, 1, 0, 0] });
  const c = tx.insertNode("memory", { user_id: "u2" }, { text: [1, 0, 0, 0] });
  tx.commit();

  const rx = db.read();
  const hits = rx.search("text", [1, 0, 0, 0], 5);
  assert.equal(hits[0].node, a);
  assert.ok(hits[0].similarity > 0.99);

  const filtered = rx.search("text", [1, 0, 0, 0], 5, Filter.eq("user_id", "u1"));
  assert.deepEqual(filtered.map((h) => h.node).sort(), [a, b].sort());
  assert.ok(!filtered.some((h) => h.node === c));

  // Float64Array fast path should give the same top hit as a plain array.
  const viaTypedArray = rx.search("text", new Float64Array([1, 0, 0, 0]), 1);
  assert.equal(viaTypedArray[0].node, a);

  const vec = rx.getVector(a, "text");
  assert.deepEqual(vec, [1, 0, 0, 0]);
  rx.close();
  db.close();
});

test("hybrid search follows graph edges", () => {
  const db = new Database(tmpPath());
  const tx = db.write();
  tx.createSpace("text", 2, "cosine");
  const seed = tx.insertNode("memory", {}, { text: [1, 0] });
  const other = tx.insertNode("memory", {}, { text: [0, 1] });
  const entity = tx.insertNode("entity", { name: "coffee" });
  tx.insertEdge(seed, entity, "mentions", 1.0);
  tx.insertEdge(other, entity, "mentions", 1.0);
  tx.commit();

  const rx = db.read();
  const scored = rx.hybridSearch("text", [1, 0], 5, null, null, 2, "both", ["mentions"]);
  const ids = scored.map((s) => s.node);
  assert.ok(ids.includes(other), "graph expansion should surface the linked memory");
  rx.close();
  db.close();
});

test("Filter combinators", () => {
  const db = new Database(tmpPath());
  const tx = db.write();
  const a = tx.insertNode("memory", { user_id: "u1", kind: "fact" });
  const b = tx.insertNode("memory", { user_id: "u1", kind: "episodic" });
  tx.insertNode("memory", { user_id: "u2", kind: "fact" });
  tx.commit();

  const rx = db.read();
  const f = Filter.eq("user_id", "u1").and(Filter.eq("kind", "fact"));
  assert.deepEqual(rx.findNodes(f).map((n) => n.id), [a]);

  const notFact = Filter.eq("user_id", "u1").and(Filter.eq("kind", "fact").not());
  assert.deepEqual(rx.findNodes(notFact).map((n) => n.id), [b]);
  rx.close();
  db.close();
});

test("errors are thrown with a recognizable tag", () => {
  const db = new Database(tmpPath());
  const rx = db.read();
  assert.throws(() => rx.search("no-such-space", [1, 0]), /NotFoundError/);
  rx.close();

  const tx = db.write();
  tx.commit();
  assert.throws(() => tx.insertNode("x"), /TransactionClosedError/);
  db.close();
});

test("reopen persists data", () => {
  const p = tmpPath();
  const db1 = new Database(p);
  const tx = db1.write();
  const id = tx.insertNode("thing", { v: 1 });
  tx.commit();
  db1.close();

  const db2 = new Database(p);
  const rx = db2.read();
  assert.equal(rx.getNode(id).props.v, 1);
  rx.close();
  db2.close();
});
