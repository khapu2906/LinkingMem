use linkingmem_core::{props, Direction, EdgeId, LinkDb, NodeId, Options, Traversal};

fn tmp() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("g.lmem");
    (dir, path)
}

/// 0→1 (1.0), 0→2 (0.5), 1→3 (0.8), 2→4 (0.6), 3→4 (1.0)  — same as v1 tests
fn v1_graph(db: &LinkDb) -> Vec<NodeId> {
    let tx = db.begin_write().unwrap();
    let n: Vec<NodeId> = (0..5)
        .map(|i| tx.insert_node("Entity", props! { "i" => i }).unwrap())
        .collect();
    for (f, t, w) in [
        (0, 1, 1.0),
        (0, 2, 0.5),
        (1, 3, 0.8),
        (2, 4, 0.6),
        (3, 4, 1.0),
    ] {
        tx.insert_edge(n[f], n[t], "rel", w, props! {}).unwrap();
    }
    tx.commit().unwrap();
    n
}

fn nodes(v: &[linkingmem_core::Visit]) -> Vec<NodeId> {
    let mut x: Vec<NodeId> = v.iter().map(|v| v.node).collect();
    x.sort();
    x
}

#[test]
fn bfs_depth0_returns_only_seeds() {
    let (_d, p) = tmp();
    let db = LinkDb::open(&p).unwrap();
    let n = v1_graph(&db);
    let r = db
        .begin_read()
        .unwrap()
        .bfs(&[n[0]], &Traversal::default().hops(0))
        .unwrap();
    assert_eq!(nodes(&r), vec![n[0]]);
    assert_eq!((r[0].hops, r[0].via, r[0].weight), (0, None, 1.0));
}

#[test]
fn bfs_depth1_and_depth2() {
    let (_d, p) = tmp();
    let db = LinkDb::open(&p).unwrap();
    let n = v1_graph(&db);
    let rx = db.begin_read().unwrap();
    let out = Traversal::default().direction(Direction::Out);

    let r1 = rx.bfs(&[n[0]], &out.clone().hops(1)).unwrap();
    assert_eq!(nodes(&r1), vec![n[0], n[1], n[2]]);
    assert!(r1.iter().filter(|v| v.node != n[0]).all(|v| v.hops == 1));

    let r2 = rx.bfs(&[n[0]], &out.hops(2)).unwrap();
    assert_eq!(nodes(&r2), n);
}

#[test]
fn bfs_path_weight_is_weight_of_first_edge() {
    let (_d, p) = tmp();
    let db = LinkDb::open(&p).unwrap();
    let n = v1_graph(&db);
    let r = db
        .begin_read()
        .unwrap()
        .bfs(
            &[n[0]],
            &Traversal::default().direction(Direction::Out).hops(1),
        )
        .unwrap();
    let w = |id| r.iter().find(|v| v.node == id).unwrap().weight;
    assert_eq!(w(n[1]), 1.0);
    assert_eq!(w(n[2]), 0.5);
    let via = r.iter().find(|v| v.node == n[2]).unwrap().via.unwrap();
    assert_eq!(
        db.begin_read().unwrap().get_edge(via).unwrap().unwrap().to,
        n[2]
    );
}

#[test]
fn bfs_respects_max_nodes_and_dedups_seeds() {
    let (_d, p) = tmp();
    let db = LinkDb::open(&p).unwrap();
    let n = v1_graph(&db);
    let rx = db.begin_read().unwrap();
    let r = rx
        .bfs(&[n[0]], &Traversal::default().hops(10).max_nodes(3))
        .unwrap();
    assert_eq!(r.len(), 3);
    let r = rx
        .bfs(&[n[0], n[1], n[0]], &Traversal::default().hops(1))
        .unwrap();
    let mut ids: Vec<_> = r.iter().map(|v| v.node).collect();
    let len = ids.len();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), len, "no duplicates");
}

#[test]
fn direction_controls_upstream_reach() {
    let (_d, p) = tmp();
    let db = LinkDb::open(&p).unwrap();
    let n = v1_graph(&db);
    let rx = db.begin_read().unwrap();
    let out = rx
        .bfs(
            &[n[4]],
            &Traversal::default().direction(Direction::Out).hops(1),
        )
        .unwrap();
    assert_eq!(nodes(&out), vec![n[4]]);
    let inn = rx
        .bfs(
            &[n[4]],
            &Traversal::default().direction(Direction::In).hops(1),
        )
        .unwrap();
    assert_eq!(nodes(&inn), vec![n[2], n[3], n[4]]);
    let both = rx.bfs(&[n[4]], &Traversal::default().hops(2)).unwrap();
    assert_eq!(nodes(&both), vec![n[0], n[1], n[2], n[3], n[4]]);
}

#[test]
fn label_filter_and_missing_seeds() {
    let (_d, p) = tmp();
    let db = LinkDb::open(&p).unwrap();
    let tx = db.begin_write().unwrap();
    let a = tx.insert_node("n", props! {}).unwrap();
    let b = tx.insert_node("n", props! {}).unwrap();
    let c = tx.insert_node("n", props! {}).unwrap();
    tx.insert_edge(a, b, "knows", 1.0, props! {}).unwrap();
    tx.insert_edge(a, c, "hates", 1.0, props! {}).unwrap();
    tx.commit().unwrap();

    let rx = db.begin_read().unwrap();
    let r = rx
        .bfs(&[a, NodeId(999)], &Traversal::default().labels(["knows"]))
        .unwrap();
    assert_eq!(nodes(&r), vec![a, b]);
}

#[test]
fn write_tx_bfs_sees_uncommitted_edges() {
    let (_d, p) = tmp();
    let db = LinkDb::open(&p).unwrap();
    let tx = db.begin_write().unwrap();
    let a = tx.insert_node("n", props! {}).unwrap();
    let b = tx.insert_node("n", props! {}).unwrap();
    tx.insert_edge(a, b, "r", 1.0, props! {}).unwrap();
    assert_eq!(
        nodes(&tx.bfs(&[a], &Traversal::default()).unwrap()),
        vec![a, b]
    );
}

#[test]
fn old_snapshot_traversal_is_isolated_from_later_commits() {
    let (_d, p) = tmp();
    let db = LinkDb::open(&p).unwrap();
    let n = v1_graph(&db);
    let old = db.begin_read().unwrap();
    // warm the cache at the old generation
    assert_eq!(
        old.bfs(&[n[0]], &Traversal::default().hops(9))
            .unwrap()
            .len(),
        5
    );

    let tx = db.begin_write().unwrap();
    let z = tx.insert_node("n", props! {}).unwrap();
    tx.insert_edge(n[4], z, "r", 1.0, props! {}).unwrap();
    tx.delete_node(n[2]).unwrap();
    tx.commit().unwrap();

    let t = Traversal::default().hops(9);
    assert_eq!(
        old.bfs(&[n[0]], &t).unwrap().len(),
        5,
        "old snapshot unchanged"
    );
    let new = db.begin_read().unwrap();
    let r = new.bfs(&[n[0]], &t).unwrap();
    assert_eq!(nodes(&r), vec![n[0], n[1], n[3], n[4], z]);
    assert_eq!(r, new.bfs_uncached(&[n[0]], &t).unwrap());
}

#[test]
fn traversal_after_reopen() {
    let (_d, p) = tmp();
    let n = {
        let db = LinkDb::open(&p).unwrap();
        v1_graph(&db)
    };
    let db = LinkDb::open(&p).unwrap();
    let r = db
        .begin_read()
        .unwrap()
        .bfs(&[n[0]], &Traversal::default().hops(9))
        .unwrap();
    assert_eq!(nodes(&r), n);
}

// ── cache ≡ on-disk adjacency under random workloads ────────────────────────

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

#[test]
fn cached_traversal_matches_tables_under_random_workload() {
    for seed in [1u64, 7, 42, 2026] {
        let (_d, p) = tmp();
        // tiny merge threshold → exercises apply() and merged() many times
        let db = LinkDb::open_with(
            &p,
            Options {
                graph_cache: true,
                merge_min_ops: 7,
                ..Options::default()
            },
        )
        .unwrap();
        let mut rng = Rng(seed);
        let mut live_nodes: Vec<NodeId> = Vec::new();
        let mut live_edges: Vec<EdgeId> = Vec::new();
        let labels = ["a", "b", "c"];

        for round in 0..60 {
            let tx = db.begin_write().unwrap();
            for _ in 0..1 + rng.below(6) {
                match rng.below(10) {
                    0..=2 => live_nodes.push(tx.insert_node("n", props! {}).unwrap()),
                    3..=6 if !live_nodes.is_empty() => {
                        let f = live_nodes[rng.below(live_nodes.len())];
                        let t = live_nodes[rng.below(live_nodes.len())];
                        let l = labels[rng.below(3)];
                        let w = rng.below(100) as f32 / 100.0;
                        live_edges.push(tx.insert_edge(f, t, l, w, props! {}).unwrap());
                    }
                    7 if !live_edges.is_empty() => {
                        let e = live_edges.swap_remove(rng.below(live_edges.len()));
                        tx.delete_edge(e).unwrap();
                    }
                    8 if !live_edges.is_empty() => {
                        let e = live_edges[rng.below(live_edges.len())];
                        tx.set_edge_weight(e, rng.below(100) as f32 / 7.0).unwrap();
                    }
                    9 if !live_nodes.is_empty() => {
                        let n = live_nodes.swap_remove(rng.below(live_nodes.len()));
                        tx.delete_node(n).unwrap();
                        live_edges.retain(|&e| tx.get_edge(e).unwrap().is_some());
                    }
                    _ => {}
                }
            }
            if rng.below(8) == 0 {
                tx.abort().unwrap();
                // resync bookkeeping with the committed state
                let rx = db.begin_read().unwrap();
                live_nodes.retain(|&n| rx.get_node(n).unwrap().is_some());
                live_edges.retain(|&e| rx.get_edge(e).unwrap().is_some());
                continue;
            }
            tx.commit().unwrap();

            let rx = db.begin_read().unwrap();
            for t in [
                Traversal::default().hops(3),
                Traversal::default().direction(Direction::Out).hops(4),
                Traversal::default().direction(Direction::In).hops(2),
                Traversal::default().labels(["a", "c"]).hops(5),
            ] {
                for &s in &live_nodes {
                    assert_eq!(
                        rx.bfs(&[s], &t).unwrap(),
                        rx.bfs_uncached(&[s], &t).unwrap(),
                        "seed={seed} round={round} start={s} {t:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn concurrent_readers_and_writer_stay_consistent() {
    let (_d, p) = tmp();
    let db = std::sync::Arc::new(
        LinkDb::open_with(
            &p,
            Options {
                graph_cache: true,
                merge_min_ops: 5,
                ..Options::default()
            },
        )
        .unwrap(),
    );
    let root = {
        let tx = db.begin_write().unwrap();
        let r = tx.insert_node("root", props! {}).unwrap();
        tx.commit().unwrap();
        r
    };
    let writer = {
        let db = db.clone();
        std::thread::spawn(move || {
            let mut prev = root;
            for _ in 0..200 {
                let tx = db.begin_write().unwrap();
                let n = tx.insert_node("n", props! {}).unwrap();
                tx.insert_edge(prev, n, "next", 1.0, props! {}).unwrap();
                tx.commit().unwrap();
                prev = n;
            }
        })
    };
    let readers: Vec<_> = (0..3)
        .map(|_| {
            let db = db.clone();
            std::thread::spawn(move || {
                let t = Traversal::default().direction(Direction::Out).hops(1000);
                for _ in 0..100 {
                    let rx = db.begin_read().unwrap();
                    let a = rx.bfs(&[root], &t).unwrap();
                    assert_eq!(a, rx.bfs_uncached(&[root], &t).unwrap());
                    // chain: count == edges + 1
                    assert_eq!(a.len() as u64, rx.edge_count().unwrap() + 1);
                }
            })
        })
        .collect();
    writer.join().unwrap();
    for r in readers {
        r.join().unwrap();
    }
}
