use linkingmem_core::{props, Filter, LinkDb, Metric, Node, NodeId, Options, SearchQuery, Value};

fn tmp() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("i.lmem");
    (dir, path)
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn vec(&mut self, d: usize) -> Vec<f32> {
        (0..d)
            .map(|_| (self.below(20_000) as f32) / 10_000.0 - 1.0)
            .collect()
    }
}

fn ids(ns: &[Node]) -> Vec<NodeId> {
    ns.iter().map(|n| n.id).collect()
}

/// Brute-force reference: scan all nodes ever created.
fn reference(db: &LinkDb, all: &[NodeId], f: &Filter) -> Vec<NodeId> {
    let rx = db.begin_read().unwrap();
    all.iter()
        .filter_map(|&id| rx.get_node(id).unwrap())
        .filter(|n| f.matches(n))
        .map(|n| n.id)
        .collect()
}

#[test]
fn index_maintained_across_all_mutations() {
    let (_d, p) = tmp();
    let db = LinkDb::open(&p).unwrap();
    let tx = db.begin_write().unwrap();
    let pre = tx
        .insert_node("m", props! { "user" => "u1", "ts" => 5 })
        .unwrap();
    tx.create_index("user").unwrap(); // backfills `pre`
    tx.create_index("ts").unwrap();
    tx.create_index("user").unwrap(); // idempotent
    assert_eq!(tx.indexes().unwrap(), vec!["ts", "user"]);
    tx.commit().unwrap();

    let mut rng = Rng(11);
    let mut all = vec![pre];
    let users = ["u1", "u2", "u3"];
    for round in 0..40 {
        let tx = db.begin_write().unwrap();
        for _ in 0..5 {
            let u = users[rng.below(3) as usize];
            let ts: Value = if rng.below(4) == 0 {
                Value::Float(rng.below(100) as f64 + 0.5)
            } else {
                Value::Int(rng.below(100) as i64)
            };
            match rng.below(6) {
                0 | 1 => all.push(
                    tx.insert_node("m", props! { "user" => u, "ts" => ts })
                        .unwrap(),
                ),
                2 => all.push(
                    tx.upsert_node(
                        &format!("k{}", rng.below(20)),
                        "m",
                        props! { "user" => u, "ts" => ts },
                    )
                    .unwrap(),
                ),
                3 => {
                    let id = all[rng.below(all.len() as u64) as usize];
                    let _ = tx.set_node_props(id, props! { "user" => u });
                }
                4 => {
                    let id = all[rng.below(all.len() as u64) as usize];
                    let _ = tx.merge_node_props(id, props! { "ts" => ts });
                }
                _ => {
                    let id = all[rng.below(all.len() as u64) as usize];
                    tx.delete_node(id).unwrap();
                }
            }
        }
        tx.commit().unwrap();

        let rx = db.begin_read().unwrap();
        for f in [
            Filter::eq("user", "u1"),
            Filter::is_in("user", ["u2", "u3"]),
            Filter::between("ts", 10, 60.5),
            Filter::gte("ts", 50.5),
            Filter::eq("user", "u2").and(Filter::lte("ts", 30)),
            Filter::eq("user", "u1").or(Filter::eq("user", "u3")),
            Filter::eq("user", "u1").and(Filter::exists("ts").not()), // partially indexed
            Filter::label("m").and(Filter::eq("ts", 7.0)),            // loose int/float
        ] {
            let mut want = reference(&db, &all, &f);
            want.sort();
            want.dedup();
            assert_eq!(
                ids(&rx.find_nodes(&f).unwrap()),
                want,
                "round {round}: {f:?}"
            );
        }
    }

    // drop_index → filters still correct via full scan
    let tx = db.begin_write().unwrap();
    assert!(tx.drop_index("user").unwrap());
    assert!(!tx.drop_index("user").unwrap());
    tx.commit().unwrap();
    let f = Filter::eq("user", "u1");
    let mut want = reference(&db, &all, &f);
    want.sort();
    want.dedup();
    assert_eq!(ids(&db.begin_read().unwrap().find_nodes(&f).unwrap()), want);
}

#[test]
fn indexed_filtered_search_is_exact_for_selective_filters() {
    let (_d, p) = tmp();
    let db = LinkDb::open_with(
        &p,
        Options {
            flat_search_threshold: 0,
            ..Options::default()
        },
    )
    .unwrap();
    let dim = 16;
    let mut rng = Rng(21);
    let mut data = Vec::new();
    let tx = db.begin_write().unwrap();
    tx.create_space("t", dim, Metric::L2).unwrap();
    tx.create_index("user").unwrap();
    for i in 0..5000u64 {
        let user = format!("u{}", i % 200); // each user: 25 vectors (0.5%)
        let n = tx
            .insert_node("m", props! { "user" => user.clone() })
            .unwrap();
        let v = rng.vec(dim);
        tx.set_vector(n, "t", &v).unwrap();
        data.push((n, user, v));
    }
    tx.commit().unwrap();

    let rx = db.begin_read().unwrap();
    for u in ["u0", "u7", "u199"] {
        let q = rng.vec(dim);
        let mut truth: Vec<(f32, NodeId)> = data
            .iter()
            .filter(|(_, user, _)| user == u)
            .map(|(n, _, v)| (v.iter().zip(&q).map(|(a, b)| (a - b) * (a - b)).sum(), *n))
            .collect();
        truth.sort_by(|a, b| a.0.total_cmp(&b.0));
        let hits = rx
            .search(
                &SearchQuery::new("t", &q)
                    .k(10)
                    .filter(Filter::eq("user", u)),
            )
            .unwrap();
        assert_eq!(
            hits.iter().map(|h| h.node).collect::<Vec<_>>(),
            truth.iter().take(10).map(|t| t.1).collect::<Vec<_>>(),
            "pre-filtered scan is exact"
        );
    }
    // residual (non-indexed) part of the filter is still enforced
    let q = rng.vec(dim);
    let f = Filter::eq("user", "u3").and(Filter::exists("nope"));
    assert!(rx
        .search(&SearchQuery::new("t", &q).k(10).filter(f))
        .unwrap()
        .is_empty());
}

#[test]
fn indexed_search_respects_snapshots() {
    let (_d, p) = tmp();
    let db = LinkDb::open(&p).unwrap();
    let tx = db.begin_write().unwrap();
    tx.create_space("t", 2, Metric::L2).unwrap();
    tx.create_index("user").unwrap();
    let a = tx.insert_node("m", props! { "user" => "u1" }).unwrap();
    tx.set_vector(a, "t", &[0.0, 0.0]).unwrap();
    tx.commit().unwrap();

    let old = db.begin_read().unwrap();
    let tx = db.begin_write().unwrap();
    tx.set_vector(a, "t", &[5.0, 5.0]).unwrap();
    let b = tx.insert_node("m", props! { "user" => "u1" }).unwrap();
    tx.set_vector(b, "t", &[1.0, 0.0]).unwrap();
    tx.commit().unwrap();

    let q = SearchQuery::new("t", &[0.0, 0.0])
        .k(10)
        .filter(Filter::eq("user", "u1"));
    let o = old.search(&q).unwrap();
    assert_eq!(
        (o.len(), o[0].node, o[0].distance),
        (1, a, 0.0),
        "old version of a, no b"
    );
    let n = db.begin_read().unwrap().search(&q).unwrap();
    assert_eq!(
        n.iter().map(|h| (h.node, h.distance)).collect::<Vec<_>>(),
        vec![(b, 1.0), (a, 50.0)]
    );
}
