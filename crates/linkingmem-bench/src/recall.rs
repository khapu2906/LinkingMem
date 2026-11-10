//! End-to-end ANN benchmark through the public `LinkDb` API.
//!
//! Measures ingest throughput, close/reopen time, recall@k vs QPS
//! across `ef`, filtered search at several selectivities, and recall after
//! streaming churn (delete + insert). Ground truth is exact brute force.
//!
//! ```text
//! cargo run --release -p linkingmem-bench --bin recall -- \
//!     --n 100000 --dim 128 --queries 200 --k 10
//! # SIFT1M-style files (http://corpus-texmex.irisa.fr/):
//! cargo run --release -p linkingmem-bench --bin recall -- \
//!     --base sift_base.fvecs --query sift_query.fvecs --metric l2 --n 1000000
//! ```

use std::collections::HashSet;
use std::io::Read;
use std::time::{Duration, Instant};

use linkingmem_core::{props, Filter, LinkDb, Metric, NodeId, Options, SearchQuery};

struct Args {
    n: usize,
    dim: usize,
    queries: usize,
    k: usize,
    efs: Vec<usize>,
    selectivities: Vec<f64>,
    churn: f64,
    metric: Metric,
    base: Option<String>,
    query: Option<String>,
    m: usize,
    ef_construction: usize,
    batch: usize,
    noise: f32,
    index: bool,
}

fn parse() -> Args {
    let mut a = Args {
        n: 50_000,
        dim: 128,
        queries: 200,
        k: 10,
        efs: vec![16, 32, 64, 128, 256],
        selectivities: vec![0.5, 0.1, 0.01],
        churn: 0.3,
        metric: Metric::Cosine,
        base: None,
        query: None,
        m: 16,
        ef_construction: 200,
        batch: 10_000,
        noise: 1.0,
        index: true,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let list = |s: &str| {
        s.split(',')
            .map(|x| x.trim().to_owned())
            .collect::<Vec<_>>()
    };
    let mut i = 0;
    while i < argv.len() {
        let (k, v) = (
            argv[i].as_str(),
            argv.get(i + 1).cloned().unwrap_or_default(),
        );
        match k {
            "--n" => a.n = v.parse().unwrap(),
            "--dim" => a.dim = v.parse().unwrap(),
            "--queries" => a.queries = v.parse().unwrap(),
            "--k" => a.k = v.parse().unwrap(),
            "--ef" => a.efs = list(&v).iter().map(|x| x.parse().unwrap()).collect(),
            "--selectivity" => {
                a.selectivities = list(&v).iter().map(|x| x.parse().unwrap()).collect()
            }
            "--churn" => a.churn = v.parse().unwrap(),
            "--metric" => {
                a.metric = match v.as_str() {
                    "cosine" => Metric::Cosine,
                    "dot" => Metric::Dot,
                    "l2" => Metric::L2,
                    _ => panic!("metric: cosine|dot|l2"),
                }
            }
            "--base" => a.base = Some(v),
            "--query" => a.query = Some(v),
            "--m" => a.m = v.parse().unwrap(),
            "--ef-construction" => a.ef_construction = v.parse().unwrap(),
            "--batch" => a.batch = v.parse().unwrap(),
            "--noise" => a.noise = v.parse().unwrap(),
            "--no-index" => {
                a.index = false;
                i += 1;
                continue;
            }
            "-h" | "--help" => {
                println!("see module docs in crates/linkingmem-bench/src/recall.rs");
                std::process::exit(0);
            }
            other => panic!("unknown flag {other}"),
        }
        i += 2;
    }
    a
}

// ── data ─────────────────────────────────────────────────────────────────────

struct Rng(u64);
impl Rng {
    fn u(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn gauss(&mut self) -> f32 {
        let (u1, u2) = (self.u(), self.u());
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
}

/// Gaussian mixture: uniform random data is unrealistically hard for ANN;
/// real embeddings are clustered.
fn synthetic(n: usize, noise: f32, rng: &mut Rng, centers: &[Vec<f32>]) -> Vec<Vec<f32>> {
    (0..n)
        .map(|_| {
            let c = &centers[(rng.u() * centers.len() as f64) as usize % centers.len()];
            c.iter().map(|x| x + noise * rng.gauss()).collect()
        })
        .collect()
}

fn read_fvecs(path: &str, limit: usize) -> Vec<Vec<f32>> {
    let mut buf = Vec::new();
    std::fs::File::open(path)
        .unwrap_or_else(|e| panic!("{path}: {e}"))
        .read_to_end(&mut buf)
        .unwrap();
    let mut out = Vec::new();
    let mut off = 0;
    while off + 4 <= buf.len() && out.len() < limit {
        let d = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        let v = buf[off..off + 4 * d]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        off += 4 * d;
        out.push(v);
    }
    out
}

// ── ground truth ─────────────────────────────────────────────────────────────

fn dist(m: Metric, a: &[f32], b: &[f32]) -> f32 {
    match m {
        Metric::Cosine => {
            let (mut d, mut na, mut nb) = (0f32, 0f32, 0f32);
            for (x, y) in a.iter().zip(b) {
                d += x * y;
                na += x * x;
                nb += y * y;
            }
            1.0 - d / (na.sqrt() * nb.sqrt())
        }
        Metric::Dot => -a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>(),
        Metric::L2 => a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum(),
    }
}

/// Exact top-k ids among `live` entries passing `keep`.
fn truth(
    m: Metric,
    data: &[(NodeId, Vec<f32>, u32)],
    q: &[f32],
    k: usize,
    keep: impl Fn(u32) -> bool,
) -> HashSet<NodeId> {
    let mut d: Vec<(f32, NodeId)> = data
        .iter()
        .filter(|(_, _, b)| keep(*b))
        .map(|(n, v, _)| (dist(m, q, v), *n))
        .collect();
    let k = k.min(d.len());
    if k == 0 {
        return HashSet::new();
    }
    d.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
    d[..k].iter().map(|x| x.1).collect()
}

// ── measurement ──────────────────────────────────────────────────────────────

struct Row {
    label: String,
    recall: f64,
    qps: f64,
    p50: Duration,
    p99: Duration,
}

fn run(
    db: &LinkDb,
    queries: &[Vec<f32>],
    truths: &[HashSet<NodeId>],
    k: usize,
    ef: usize,
    filter: Option<Filter>,
    label: String,
) -> Row {
    let rx = db.begin_read().unwrap();
    let mut lat = Vec::with_capacity(queries.len());
    let mut hit = 0usize;
    let mut want = 0usize;
    let t0 = Instant::now();
    for (q, t) in queries.iter().zip(truths) {
        let mut sq = SearchQuery::new("v", q).k(k).ef(ef);
        if let Some(f) = &filter {
            sq = sq.filter(f.clone());
        }
        let s = Instant::now();
        let hits = rx.search(&sq).unwrap();
        lat.push(s.elapsed());
        hit += hits.iter().filter(|h| t.contains(&h.node)).count();
        want += t.len();
    }
    let total = t0.elapsed();
    lat.sort();
    Row {
        label,
        recall: if want == 0 {
            1.0
        } else {
            hit as f64 / want as f64
        },
        qps: queries.len() as f64 / total.as_secs_f64(),
        p50: lat[lat.len() / 2],
        p99: lat[(lat.len() * 99 / 100).min(lat.len() - 1)],
    }
}

fn print_table(title: &str, rows: &[Row]) {
    println!("\n### {title}\n");
    println!("| config | recall@k | QPS | p50 | p99 |");
    println!("|---|---|---|---|---|");
    for r in rows {
        println!(
            "| {} | {:.4} | {:.0} | {:.1?} | {:.1?} |",
            r.label, r.recall, r.qps, r.p50, r.p99
        );
    }
}

fn ingest(
    db: &LinkDb,
    vs: &[Vec<f32>],
    batch: usize,
    bucket0: usize,
) -> Vec<(NodeId, Vec<f32>, u32)> {
    let mut out = Vec::with_capacity(vs.len());
    for (ci, chunk) in vs.chunks(batch.max(1)).enumerate() {
        let tx = db.begin_write().unwrap();
        for (j, v) in chunk.iter().enumerate() {
            // bucket in 0..100 → filters of any selectivity in 1% steps
            let bucket = ((bucket0 + ci * batch + j) * 37 % 100) as u32;
            let n = tx
                .insert_node("doc", props! { "bucket" => bucket })
                .unwrap();
            tx.set_vector(n, "v", v).unwrap();
            out.push((n, v.clone(), bucket));
        }
        tx.commit().unwrap();
    }
    out
}

fn main() {
    let a = parse();
    let mut rng = Rng(0x5EED);

    let (base, queries) = match (&a.base, &a.query) {
        (Some(b), Some(q)) => (read_fvecs(b, a.n), read_fvecs(q, a.queries)),
        (None, None) => {
            let centers: Vec<Vec<f32>> = (0..256)
                .map(|_| (0..a.dim).map(|_| rng.gauss()).collect())
                .collect();
            let base = synthetic(a.n, a.noise, &mut rng, &centers);
            let q = synthetic(a.queries, a.noise, &mut rng, &centers);
            (base, q)
        }
        _ => panic!("--base and --query must be given together"),
    };
    let dim = base[0].len();
    let n = base.len();
    let synth = format!(
        "synthetic gaussian mixture (256 clusters, noise σ={})",
        a.noise
    );
    let dataset = a.base.as_deref().unwrap_or(&synth);

    println!("## LinkingMem recall benchmark\n");
    println!("- dataset: {dataset}");
    println!(
        "- n = {n}, dim = {dim}, queries = {}, k = {}, metric = {:?}",
        queries.len(),
        a.k,
        a.metric
    );
    println!(
        "- HNSW m = {}, ef_construction = {}",
        a.m, a.ef_construction
    );
    println!(
        "- property index on `bucket`: {}",
        if a.index { "yes" } else { "no" }
    );
    println!("- single-threaded queries, end-to-end through LinkDb (redb + index)");

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bench.lmem");
    let opts = Options {
        hnsw_m: a.m,
        hnsw_ef_construction: a.ef_construction,
        flat_search_threshold: 0,
        ..Options::default()
    };

    // ── ingest ──
    let db = LinkDb::open_with(&path, opts.clone()).unwrap();
    {
        let tx = db.begin_write().unwrap();
        tx.create_space("v", dim, a.metric).unwrap();
        if a.index {
            tx.create_index("bucket").unwrap();
        }
        tx.commit().unwrap();
    }
    let t = Instant::now();
    let mut data = ingest(&db, &base, a.batch, 0);
    let ingest_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    drop(db); // checkpoint on close
    let close_s = t.elapsed().as_secs_f64();
    let file_mb = std::fs::metadata(&path).unwrap().len() as f64 / 1e6;

    let t = Instant::now();
    let db = LinkDb::open_with(&path, opts).unwrap();
    let reopen_s = t.elapsed().as_secs_f64();

    println!("\n### Build\n");
    println!("| metric | value |");
    println!("|---|---|");
    println!(
        "| ingest (nodes + vectors + index) | {:.1} s ({:.0} vec/s) |",
        ingest_s,
        n as f64 / ingest_s
    );
    println!("| close (index checkpoint) | {close_s:.2} s |");
    let how = if db.index_load_report().iter().all(|r| r.1) {
        "snapshot load"
    } else {
        "index rebuild"
    };
    println!("| reopen ({how}) | {reopen_s:.2} s |");
    println!("| file size | {file_mb:.1} MB |");

    // ── recall vs ef ──
    let truths: Vec<_> = queries
        .iter()
        .map(|q| truth(a.metric, &data, q, a.k, |_| true))
        .collect();
    let rows: Vec<Row> = a
        .efs
        .iter()
        .map(|&ef| run(&db, &queries, &truths, a.k, ef, None, format!("ef={ef}")))
        .collect();
    print_table("Recall vs QPS (unfiltered)", &rows);

    // ── filtered ──
    let ef_f = 128;
    let rows: Vec<Row> = a
        .selectivities
        .iter()
        .map(|&s| {
            let cut = ((s * 100.0).round() as u32).clamp(1, 100);
            let keep = move |b: u32| b < cut;
            let ts: Vec<_> = queries
                .iter()
                .map(|q| truth(a.metric, &data, q, a.k, keep))
                .collect();
            let f = Filter::lte("bucket", (cut - 1) as f64);
            run(
                &db,
                &queries,
                &ts,
                a.k,
                ef_f,
                Some(f),
                format!("selectivity={:.0}% ef={ef_f}", cut),
            )
        })
        .collect();
    print_table("Filtered search", &rows);

    // ── churn ──
    if a.churn > 0.0 {
        let del = (n as f64 * a.churn) as usize;
        let t = Instant::now();
        let tx = db.begin_write().unwrap();
        let mut victims = HashSet::new();
        for i in 0..del {
            let idx = (i * 7919) % data.len();
            if victims.insert(idx) {
                tx.delete_node(data[idx].0).unwrap();
            }
        }
        tx.commit().unwrap();
        let mut keep = Vec::with_capacity(data.len());
        for (i, d) in data.into_iter().enumerate() {
            if !victims.contains(&i) {
                keep.push(d);
            }
        }
        data = keep;
        let fresh = match &a.base {
            Some(_) => base
                .iter()
                .take(victims.len())
                .map(|v| v.iter().map(|x| x * 1.01).collect())
                .collect(),
            None => {
                let centers: Vec<Vec<f32>> = (0..256)
                    .map(|_| (0..dim).map(|_| rng.gauss()).collect())
                    .collect();
                synthetic(victims.len(), a.noise, &mut rng, &centers)
            }
        };
        data.extend(ingest(&db, &fresh, a.batch, n));
        let churn_s = t.elapsed().as_secs_f64();
        let truths: Vec<_> = queries
            .iter()
            .map(|q| truth(a.metric, &data, q, a.k, |_| true))
            .collect();
        let rows: Vec<Row> = a
            .efs
            .iter()
            .map(|&ef| run(&db, &queries, &truths, a.k, ef, None, format!("ef={ef}")))
            .collect();
        print_table(
            &format!(
                "After churn: deleted {} ({:.0}%) + inserted {} in {:.1} s",
                victims.len(),
                a.churn * 100.0,
                victims.len(),
                churn_s
            ),
            &rows,
        );
    }
}
