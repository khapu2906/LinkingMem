//! BFS over a random graph: in-memory CSR+delta view vs on-disk adjacency.
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use linkingmem_core::{props, Direction, LinkDb, NodeId, Traversal};

const NODES: usize = 20_000;
const EDGES: usize = 100_000;

fn build(path: &std::path::Path) -> (LinkDb, Vec<NodeId>) {
    let db = LinkDb::open(path).unwrap();
    let tx = db.begin_write().unwrap();
    let ids: Vec<NodeId> = (0..NODES)
        .map(|_| tx.insert_node("n", props! {}).unwrap())
        .collect();
    let mut x: u64 = 0x9E3779B97F4A7C15;
    let mut rnd = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % NODES as u64) as usize
    };
    for _ in 0..EDGES {
        let (a, b) = (rnd(), rnd());
        tx.insert_edge(ids[a], ids[b], "r", 1.0, props! {}).unwrap();
    }
    tx.commit().unwrap();
    (db, ids)
}

fn bench(c: &mut Criterion) {
    let dir = tempfile::tempdir().unwrap();
    let (db, ids) = build(&dir.path().join("bench.lmem"));
    let rx = db.begin_read().unwrap();
    let seeds: Vec<NodeId> = ids.iter().step_by(NODES / 8).copied().collect();
    rx.bfs(&seeds, &Traversal::default()).unwrap(); // build view once

    let mut g = c.benchmark_group("bfs_20k_nodes_100k_edges");
    for hops in [1u32, 2, 3] {
        let t = Traversal::default()
            .direction(Direction::Both)
            .hops(hops)
            .max_nodes(2_000);
        g.bench_with_input(BenchmarkId::new("cached", hops), &t, |b, t| {
            b.iter(|| rx.bfs(&seeds, t).unwrap())
        });
        g.bench_with_input(BenchmarkId::new("tables", hops), &t, |b, t| {
            b.iter(|| rx.bfs_uncached(&seeds, t).unwrap())
        });
    }
    g.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
