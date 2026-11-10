use linkingmem_core::{props, LinkDb, Metric, NodeId, Options, SearchQuery};

fn tmp() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p.lmem");
    (dir, path)
}

fn opts() -> Options {
    Options {
        flat_search_threshold: 0,
        ..Options::default()
    }
}

fn vec(i: u64, d: usize) -> Vec<f32> {
    (0..d as u64)
        .map(|j| ((i * 2654435761 + j * 40503) % 1000) as f32 / 500.0 - 1.0)
        .collect()
}

fn results(db: &LinkDb) -> Vec<Vec<(NodeId, f32)>> {
    let rx = db.begin_read().unwrap();
    (0..20u64)
        .map(|i| {
            let q = vec(i * 7919 + 3, 12);
            rx.search(&SearchQuery::new("t", &q).k(10))
                .unwrap()
                .into_iter()
                .map(|h| (h.node, h.distance))
                .collect()
        })
        .collect()
}

#[test]
fn reopen_loads_snapshot_instead_of_rebuilding() {
    let (_d, p) = tmp();
    let before;
    {
        let db = LinkDb::open_with(&p, opts()).unwrap();
        let tx = db.begin_write().unwrap();
        tx.create_space("t", 12, Metric::Cosine).unwrap();
        tx.create_space("empty", 4, Metric::L2).unwrap();
        let mut ids = Vec::new();
        for i in 0..3000 {
            let n = tx.insert_node("m", props! {}).unwrap();
            tx.set_vector(n, "t", &vec(i, 12)).unwrap();
            ids.push(n);
        }
        tx.commit().unwrap();
        // retired slots (no compaction yet) must survive the snapshot too
        let tx = db.begin_write().unwrap();
        for n in ids.iter().step_by(10) {
            tx.delete_node(*n).unwrap();
        }
        tx.commit().unwrap();
        before = results(&db);
    } // drop → checkpoint

    let db = LinkDb::open_with(&p, opts()).unwrap();
    let mut rep = db.index_load_report();
    rep.sort();
    assert_eq!(rep, vec![("empty".into(), true), ("t".into(), true)]);
    assert_eq!(
        results(&db),
        before,
        "identical results from the restored index"
    );

    // the restored index stays fully writable
    let tx = db.begin_write().unwrap();
    let n = tx.insert_node("m", props! {}).unwrap();
    tx.set_vector(n, "t", &vec(424242, 12)).unwrap();
    tx.commit().unwrap();
    let q = vec(424242, 12);
    // vec() repeats every 1000 ids, so several nodes tie at distance 0
    let top = db
        .begin_read()
        .unwrap()
        .search(&SearchQuery::new("t", &q).k(5))
        .unwrap();
    assert!(
        top.iter().any(|h| h.node == n && h.distance.abs() < 1e-5),
        "{top:?}"
    );
}

#[test]
fn stale_snapshot_triggers_rebuild_and_stays_correct() {
    let (_d, p) = tmp();
    {
        let db = LinkDb::open_with(&p, opts()).unwrap();
        let tx = db.begin_write().unwrap();
        tx.create_space("t", 12, Metric::Cosine).unwrap();
        for i in 0..500 {
            let n = tx.insert_node("m", props! {}).unwrap();
            tx.set_vector(n, "t", &vec(i, 12)).unwrap();
        }
        tx.commit().unwrap();
    } // snapshot saved at this generation
    let expected;
    {
        // simulate a crash: changes committed, but no checkpoint on close
        let db = LinkDb::open_with(
            &p,
            Options {
                checkpoint_on_close: false,
                ..opts()
            },
        )
        .unwrap();
        let tx = db.begin_write().unwrap();
        tx.delete_node(NodeId(1)).unwrap();
        let n = tx.insert_node("m", props! {}).unwrap();
        tx.set_vector(n, "t", &vec(999, 12)).unwrap();
        tx.commit().unwrap();
        expected = results(&db);
    }
    let db = LinkDb::open_with(&p, opts()).unwrap();
    assert_eq!(
        db.index_load_report(),
        vec![("t".into(), false)],
        "stale → rebuilt"
    );
    let got = results(&db);
    // rebuilt graph may differ structurally; compare result sets per query
    for (g, e) in got.iter().zip(&expected) {
        let gi: Vec<_> = g.iter().map(|x| x.0).collect();
        let ei: Vec<_> = e.iter().map(|x| x.0).collect();
        assert_eq!(gi, ei);
    }
    drop(db);
    // the rebuild was checkpointed immediately → next open loads it
    let db = LinkDb::open_with(&p, opts()).unwrap();
    assert_eq!(db.index_load_report(), vec![("t".into(), true)]);
}

#[test]
fn changed_hnsw_params_force_rebuild() {
    let (_d, p) = tmp();
    {
        let db = LinkDb::open_with(&p, opts()).unwrap();
        let tx = db.begin_write().unwrap();
        tx.create_space("t", 12, Metric::Cosine).unwrap();
        let n = tx.insert_node("m", props! {}).unwrap();
        tx.set_vector(n, "t", &vec(1, 12)).unwrap();
        tx.commit().unwrap();
    }
    let db = LinkDb::open_with(
        &p,
        Options {
            hnsw_m: 8,
            ..opts()
        },
    )
    .unwrap();
    assert_eq!(db.index_load_report(), vec![("t".into(), false)]);
}
