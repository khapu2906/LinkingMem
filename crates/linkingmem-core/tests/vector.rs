use linkingmem_core::{
    props, Direction, Error, Filter, HybridQuery, LinkDb, Metric, NodeId, Options, Scoring,
    SearchQuery, Traversal,
};

fn tmp() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.lmem");
    (dir, path)
}

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % 20_000) as f32 / 10_000.0 - 1.0
    }
    fn vec(&mut self, d: usize) -> Vec<f32> {
        (0..d).map(|_| self.f()).collect()
    }
}

fn cos(a: &[f32], b: &[f32]) -> f32 {
    let d: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    d / (na * nb)
}

#[test]
fn space_lifecycle_and_validation() {
    let (_d, p) = tmp();
    let db = LinkDb::open(&p).unwrap();
    let tx = db.begin_write().unwrap();
    tx.create_space("text", 3, Metric::Cosine).unwrap();
    tx.create_space("text", 3, Metric::Cosine).unwrap(); // idempotent
    assert!(matches!(
        tx.create_space("text", 4, Metric::Cosine),
        Err(Error::SpaceConflict(_))
    ));
    assert!(matches!(
        tx.create_space("x", 0, Metric::L2),
        Err(Error::InvalidVector(_))
    ));

    let n = tx.insert_node("m", props! {}).unwrap();
    assert!(matches!(
        tx.set_vector(n, "text", &[1.0, 2.0]),
        Err(Error::DimensionMismatch {
            expected: 3,
            got: 2
        })
    ));
    assert!(matches!(
        tx.set_vector(n, "text", &[f32::NAN, 0.0, 1.0]),
        Err(Error::InvalidVector(_))
    ));
    assert!(matches!(
        tx.set_vector(n, "text", &[0.0; 3]),
        Err(Error::InvalidVector(_))
    ));
    assert!(matches!(
        tx.set_vector(n, "nope", &[1.0; 3]),
        Err(Error::SpaceNotFound(_))
    ));
    assert!(matches!(
        tx.set_vector(NodeId(99), "text", &[1.0; 3]),
        Err(Error::NodeNotFound(_))
    ));

    tx.set_vector(n, "text", &[3.0, 0.0, 4.0]).unwrap();
    let v = tx.get_vector(n, "text").unwrap().unwrap();
    assert!(
        (v[0] - 0.6).abs() < 1e-6 && (v[2] - 0.8).abs() < 1e-6,
        "normalised"
    );
    tx.commit().unwrap();

    let rx = db.begin_read().unwrap();
    let s = rx.spaces().unwrap();
    assert_eq!(
        (s[0].name.as_str(), s[0].dim, s[0].metric, s[0].len),
        ("text", 3, Metric::Cosine, 1)
    );
}

#[test]
fn exact_search_small_space() {
    let (_d, p) = tmp();
    let db = LinkDb::open(&p).unwrap();
    let mut rng = Rng(3);
    let tx = db.begin_write().unwrap();
    tx.create_space("t", 8, Metric::Cosine).unwrap();
    let mut data = Vec::new();
    for _ in 0..300 {
        let n = tx.insert_node("m", props! {}).unwrap();
        let v = rng.vec(8);
        tx.set_vector(n, "t", &v).unwrap();
        data.push((n, v));
    }
    tx.commit().unwrap();

    let q = rng.vec(8);
    let mut truth: Vec<(NodeId, f32)> = data.iter().map(|(n, v)| (*n, cos(&q, v))).collect();
    truth.sort_by(|a, b| b.1.total_cmp(&a.1));
    let hits = db
        .begin_read()
        .unwrap()
        .search(&SearchQuery::new("t", &q).k(5))
        .unwrap();
    assert_eq!(
        hits.iter().map(|h| h.node).collect::<Vec<_>>(),
        truth.iter().take(5).map(|t| t.0).collect::<Vec<_>>()
    );
    assert!((hits[0].similarity - truth[0].1).abs() < 1e-4);
    assert!((hits[0].distance - (1.0 - truth[0].1)).abs() < 1e-4);
}

#[test]
fn filter_isolates_scopes() {
    let (_d, p) = tmp();
    let db = LinkDb::open(&p).unwrap();
    let mut rng = Rng(9);
    let tx = db.begin_write().unwrap();
    tx.create_space("t", 4, Metric::Cosine).unwrap();
    for i in 0..200 {
        let user = if i % 10 == 0 { "u1" } else { "u2" };
        let n = tx
            .insert_node("memory", props! { "user_id" => user, "ts" => i })
            .unwrap();
        tx.set_vector(n, "t", &rng.vec(4)).unwrap();
    }
    tx.commit().unwrap();
    let rx = db.begin_read().unwrap();
    let q = rng.vec(4);
    let f = Filter::eq("user_id", "u1").and(Filter::gte("ts", 100));
    let hits = rx
        .search(&SearchQuery::new("t", &q).k(50).filter(f.clone()))
        .unwrap();
    assert_eq!(hits.len(), 10, "u1 has 10 memories with ts >= 100");
    for h in &hits {
        assert!(f.matches(&rx.get_node(h.node).unwrap().unwrap()));
    }
}

#[test]
fn snapshots_abort_reopen_and_delete() {
    let (_d, p) = tmp();
    let (a, b);
    {
        let db = LinkDb::open(&p).unwrap();
        let tx = db.begin_write().unwrap();
        tx.create_space("t", 2, Metric::L2).unwrap();
        a = tx.insert_node("m", props! {}).unwrap();
        tx.set_vector(a, "t", &[0.0, 0.0]).unwrap();
        tx.commit().unwrap();

        let old = db.begin_read().unwrap();
        let tx = db.begin_write().unwrap();
        b = tx.insert_node("m", props! {}).unwrap();
        tx.set_vector(b, "t", &[0.1, 0.0]).unwrap();
        tx.set_vector(a, "t", &[9.0, 9.0]).unwrap(); // move a far away
        tx.commit().unwrap();

        let q = SearchQuery::new("t", &[0.0, 0.0]).k(10);
        let old_hits = old.search(&q).unwrap();
        assert_eq!(old_hits.len(), 1, "old snapshot does not see b");
        assert_eq!(
            (old_hits[0].node, old_hits[0].distance),
            (a, 0.0),
            "old vector of a"
        );
        let new_hits = db.begin_read().unwrap().search(&q).unwrap();
        assert_eq!(
            new_hits.iter().map(|h| h.node).collect::<Vec<_>>(),
            vec![b, a]
        );

        // aborted vector writes never become visible
        let tx = db.begin_write().unwrap();
        let c = tx.insert_node("m", props! {}).unwrap();
        tx.set_vector(c, "t", &[0.0, 0.0]).unwrap();
        tx.abort().unwrap();
        assert_eq!(db.begin_read().unwrap().search(&q).unwrap().len(), 2);
    }
    // reopen: index rebuilt from storage
    let db = LinkDb::open(&p).unwrap();
    let q = SearchQuery::new("t", &[0.0, 0.0]).k(10);
    assert_eq!(
        db.begin_read()
            .unwrap()
            .search(&q)
            .unwrap()
            .iter()
            .map(|h| h.node)
            .collect::<Vec<_>>(),
        vec![b, a]
    );

    let tx = db.begin_write().unwrap();
    tx.delete_node(b).unwrap();
    assert!(tx.remove_vector(a, "t").unwrap());
    assert!(!tx.remove_vector(a, "t").unwrap());
    tx.commit().unwrap();
    let rx = db.begin_read().unwrap();
    assert!(rx.search(&q).unwrap().is_empty());
    assert_eq!(rx.spaces().unwrap()[0].len, 0);
}

#[test]
fn hnsw_recall_with_churn_and_compaction() {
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
    let mut rng = Rng(77);
    let mut live: Vec<(NodeId, Vec<f32>)> = Vec::new();
    let tx = db.begin_write().unwrap();
    tx.create_space("t", dim, Metric::Cosine).unwrap();
    for _ in 0..4000 {
        let n = tx.insert_node("m", props! {}).unwrap();
        let v = rng.vec(dim);
        tx.set_vector(n, "t", &v).unwrap();
        live.push((n, v));
    }
    tx.commit().unwrap();

    // delete half (crosses the compaction threshold), insert 1000 new
    let tx = db.begin_write().unwrap();
    for (n, _) in live.iter().step_by(2) {
        tx.delete_node(*n).unwrap();
    }
    tx.commit().unwrap();
    live = live.into_iter().skip(1).step_by(2).collect();
    let tx = db.begin_write().unwrap(); // this commit compacts first
    for _ in 0..1000 {
        let n = tx.insert_node("m", props! {}).unwrap();
        let v = rng.vec(dim);
        tx.set_vector(n, "t", &v).unwrap();
        live.push((n, v));
    }
    tx.commit().unwrap();

    let rx = db.begin_read().unwrap();
    let mut total = 0.0;
    for _ in 0..50 {
        let q = rng.vec(dim);
        let mut truth: Vec<(NodeId, f32)> = live.iter().map(|(n, v)| (*n, cos(&q, v))).collect();
        truth.sort_by(|a, b| b.1.total_cmp(&a.1));
        let truth: Vec<NodeId> = truth.iter().take(10).map(|t| t.0).collect();
        let hits = rx.search(&SearchQuery::new("t", &q).k(10).ef(100)).unwrap();
        total += hits.iter().filter(|h| truth.contains(&h.node)).count() as f32 / 10.0;
    }
    let recall = total / 50.0;
    assert!(recall >= 0.9, "recall@10 = {recall}");
}

#[test]
fn hybrid_search_expands_scores_and_respects_filter() {
    let (_d, p) = tmp();
    let db = LinkDb::open(&p).unwrap();
    let tx = db.begin_write().unwrap();
    tx.create_space("t", 2, Metric::Cosine).unwrap();
    let mem = |user: &str, v: [f32; 2]| {
        let n = tx
            .insert_node("memory", props! { "user_id" => user })
            .unwrap();
        tx.set_vector(n, "t", &v).unwrap();
        n
    };
    let m1 = mem("u1", [1.0, 0.0]); // best match
    let m2 = mem("u1", [0.0, 1.0]); // orthogonal
    let other = mem("u2", [1.0, 0.01]); // close, but another user
    let coffee = tx
        .upsert_node("entity:coffee", "entity", props! { "user_id" => "u1" })
        .unwrap();
    let leak = tx
        .upsert_node("entity:secret", "entity", props! { "user_id" => "u2" })
        .unwrap();
    tx.insert_edge(m1, coffee, "mentions", 0.9, props! {})
        .unwrap();
    tx.insert_edge(m1, leak, "mentions", 1.0, props! {})
        .unwrap();
    tx.insert_edge(m2, coffee, "mentions", 0.9, props! {})
        .unwrap();
    tx.commit().unwrap();

    let rx = db.begin_read().unwrap();
    let q = [1.0, 0.0];
    let res = rx
        .hybrid_search(
            &HybridQuery::new(
                SearchQuery::new("t", &q)
                    .k(1)
                    .filter(Filter::eq("user_id", "u1")),
            )
            .expand(Traversal::default().direction(Direction::Out).hops(1))
            .scoring(Scoring::balanced()),
        )
        .unwrap();
    let ids: Vec<NodeId> = res.iter().map(|s| s.node).collect();
    assert_eq!(
        ids,
        vec![m1, coffee],
        "seed first, entity expanded, u2 nodes excluded"
    );
    assert!(!ids.contains(&other) && !ids.contains(&leak));
    let s = &res[1];
    assert_eq!((s.hops, s.is_seed, s.similarity), (1, false, 0.0));
    // 0.5*0 + 0.3*(0.9/2) + 0.2*(2/(2+8))
    assert!(
        (s.score - (0.3 * 0.45 + 0.2 * 0.2)).abs() < 1e-5,
        "{}",
        s.score
    );
    assert!(res[0].is_seed && (res[0].similarity - 1.0).abs() < 1e-6);
}

#[test]
fn concurrent_writers_and_searchers_see_exact_snapshots() {
    let (_d, p) = tmp();
    let db = std::sync::Arc::new(LinkDb::open(&p).unwrap());
    {
        let tx = db.begin_write().unwrap();
        tx.create_space("t", 4, Metric::Cosine).unwrap();
        tx.commit().unwrap();
    }
    let w = {
        let db = db.clone();
        std::thread::spawn(move || {
            let mut rng = Rng(5);
            for _ in 0..150 {
                let tx = db.begin_write().unwrap();
                let n = tx.insert_node("m", props! {}).unwrap();
                tx.set_vector(n, "t", &rng.vec(4)).unwrap();
                tx.commit().unwrap();
            }
        })
    };
    let readers: Vec<_> = (0..3)
        .map(|_| {
            let db = db.clone();
            std::thread::spawn(move || {
                for _ in 0..200 {
                    let rx = db.begin_read().unwrap();
                    let n = rx.spaces().unwrap()[0].len as usize;
                    let hits = rx
                        .search(&SearchQuery::new("t", &[1.0, 0.0, 0.0, 0.0]).k(1000))
                        .unwrap();
                    assert_eq!(hits.len(), n, "search sees exactly the snapshot's vectors");
                }
            })
        })
        .collect();
    w.join().unwrap();
    for r in readers {
        r.join().unwrap();
    }
}
