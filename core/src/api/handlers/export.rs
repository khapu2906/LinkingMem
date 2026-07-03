/// Export and Import handlers.
///
/// Endpoints:
///   GET  /export/graph?format=json    — download full graph as JSON attachment
///   GET  /export/graph?format=ndjson  — stream graph as newline-delimited JSON
///   POST /export/graph                — same as GET but format/options in JSON body
///   POST /import/graph                — import via JSON body
///   POST /import/graph/upload         — import via multipart file upload

use axum::{
    body::Body,
    extract::{Multipart, Query, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde::Deserialize;

use crate::{
    api::{dto::export::{ExportEdge, ExportNode, ExportStats, GraphExport, NdjsonLine}, ApiError},
    app_state::AppState,
    vector::hnsw::normalise,
};

/// Max texts per embed HTTP request — mirrors `ingest.rs::EMBED_CHUNK`.
const EMBED_CHUNK: usize = 256;

// ── query params / body ───────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
pub struct ExportParams {
    /// `json` (default) or `ndjson`
    #[serde(default = "default_format")]
    pub format: String,
}

/// Body accepted by `POST /export/graph`.
#[derive(Debug, Deserialize, Default)]
pub struct ExportBody {
    /// `"json"` (default) or `"ndjson"`
    #[serde(default = "default_format")]
    pub format: String,
}

fn default_format() -> String {
    "json".into()
}

// ── helpers ───────────────────────────────────────────────────────────────────

/// Collect nodes + edges from the live graph (base CSR) and pending delta.
async fn collect_export_data(s: &AppState) -> (Vec<ExportNode>, Vec<ExportEdge>) {
    let graph = s.graph.read().await.clone();

    // Build a name lookup: node_id → name
    let id_to_name: Vec<String> = graph.nodes.iter().map(|n| n.name.clone()).collect();

    // Nodes from CSR
    let mut nodes: Vec<ExportNode> = graph
        .nodes
        .iter()
        .map(|n| ExportNode {
            name: n.name.clone(),
            node_type: n.node_type.clone(),
            props: n.props.clone(),
            full_context: n.full_context.clone(),
            embed_context: n.embed_context.clone(),
            image_url: n.image_url.clone(),
        })
        .collect();

    // Edges from CSR
    let csr_edges = graph.all_edges();
    let mut edges: Vec<ExportEdge> = csr_edges
        .iter()
        .map(|e| ExportEdge {
            from: id_to_name
                .get(e.from as usize)
                .cloned()
                .unwrap_or_default(),
            to: id_to_name
                .get(e.to as usize)
                .cloned()
                .unwrap_or_default(),
            edge_type: e.edge_type.clone(),
            weight: e.weight,
            full_context: e.full_context.clone(),
            embed_context: e.embed_context.clone(),
        })
        .collect();

    // Include delta (not yet merged into CSR)
    {
        let delta = s.delta.read();

        // Delta nodes — IDs start after CSR node count
        let base_count = graph.num_nodes();
        let delta_id_to_name: Vec<String> = delta
            .new_nodes
            .iter()
            .map(|n| n.name.clone())
            .collect();

        for n in &delta.new_nodes {
            nodes.push(ExportNode {
                name: n.name.clone(),
                node_type: n.node_type.clone(),
                props: n.props.clone(),
                full_context: n.full_context.clone(),
                embed_context: n.embed_context.clone(),
                image_url: n.image_url.clone(),
            });
        }

        // Delta edges — resolve IDs using both CSR names and delta names
        let resolve_id = |id: u32| -> String {
            if (id as usize) < base_count {
                id_to_name.get(id as usize).cloned().unwrap_or_default()
            } else {
                delta_id_to_name
                    .get(id as usize - base_count)
                    .cloned()
                    .unwrap_or_default()
            }
        };

        for e in &delta.new_edges {
            edges.push(ExportEdge {
                from: resolve_id(e.from),
                to: resolve_id(e.to),
                edge_type: e.edge_type.clone(),
                weight: e.weight,
                full_context: e.full_context.clone(),
                embed_context: e.embed_context.clone(),
            });
        }
    }

    (nodes, edges)
}

fn now_rfc3339() -> String {
    // Use std time — no chrono dependency required.
    // Format: "YYYY-MM-DDTHH:MM:SSZ" (UTC, second precision)
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let (y, mo, d, h, mi, s) = epoch_to_ymd_hms(secs);
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}Z")
}

fn epoch_to_ymd_hms(mut secs: u64) -> (u32, u32, u32, u32, u32, u32) {
    let s = (secs % 60) as u32; secs /= 60;
    let mi = (secs % 60) as u32; secs /= 60;
    let h = (secs % 24) as u32; secs /= 24;
    // days since 1970-01-01
    let mut days = secs;
    let mut y = 1970u32;
    loop {
        let dy = if is_leap(y) { 366 } else { 365 };
        if days < dy { break; }
        days -= dy;
        y += 1;
    }
    let months = if is_leap(y) {
        [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    } else {
        [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    };
    let mut mo = 1u32;
    for &dm in &months {
        if days < dm { break; }
        days -= dm;
        mo += 1;
    }
    (y, mo, days as u32 + 1, h, mi, s)
}

fn is_leap(y: u32) -> bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

// ── GET /export/graph ─────────────────────────────────────────────────────────

pub async fn handle_export_graph(
    State(s): State<AppState>,
    Query(params): Query<ExportParams>,
) -> Response {
    let (nodes, edges) = collect_export_data(&s).await;
    let exported_at = now_rfc3339();
    match params.format.as_str() {
        "ndjson" => export_ndjson(nodes, edges, exported_at),
        _ => export_json(nodes, edges, exported_at),
    }
}

/// POST /export/graph — same as GET but accepts format in JSON body.
/// Useful when the client prefers POST or wants to extend with filters later.
pub async fn handle_export_graph_post(
    State(s): State<AppState>,
    body: Option<Json<ExportBody>>,
) -> Response {
    let format = body.map(|Json(b)| b.format).unwrap_or_else(default_format);
    let (nodes, edges) = collect_export_data(&s).await;
    let exported_at = now_rfc3339();
    match format.as_str() {
        "ndjson" => export_ndjson(nodes, edges, exported_at),
        _ => export_json(nodes, edges, exported_at),
    }
}

fn export_json(nodes: Vec<ExportNode>, edges: Vec<ExportEdge>, exported_at: String) -> Response {
    let payload = GraphExport {
        version: "1".into(),
        exported_at,
        stats: ExportStats {
            nodes: nodes.len(),
            edges: edges.len(),
        },
        nodes,
        edges,
    };

    match serde_json::to_vec_pretty(&payload) {
        Ok(bytes) => Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/json")
            .header(
                header::CONTENT_DISPOSITION,
                "attachment; filename=\"graph_export.json\"",
            )
            .body(Body::from(bytes))
            .unwrap(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("serialization error: {e}"),
        )
            .into_response(),
    }
}

fn export_ndjson(nodes: Vec<ExportNode>, edges: Vec<ExportEdge>, exported_at: String) -> Response {
    let mut lines = Vec::new();

    let meta = NdjsonLine::Meta {
        version: "1".into(),
        exported_at,
        nodes: nodes.len(),
        edges: edges.len(),
    };
    if let Ok(s) = serde_json::to_string(&meta) {
        lines.push(s);
    }

    for n in nodes {
        let line = NdjsonLine::Node {
            name: n.name,
            node_type: n.node_type,
            props: n.props,
            full_context: n.full_context,
            embed_context: n.embed_context,
            image_url: n.image_url,
        };
        if let Ok(s) = serde_json::to_string(&line) {
            lines.push(s);
        }
    }

    for e in edges {
        let line = NdjsonLine::Edge {
            from: e.from,
            to: e.to,
            edge_type: e.edge_type,
            weight: e.weight,
            full_context: e.full_context,
            embed_context: e.embed_context,
        };
        if let Ok(s) = serde_json::to_string(&line) {
            lines.push(s);
        }
    }

    let body = lines.join("\n") + "\n";

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/x-ndjson")
        .header(
            header::CONTENT_DISPOSITION,
            "attachment; filename=\"graph_export.ndjson\"",
        )
        .body(Body::from(body))
        .unwrap()
}

// ── POST /import/graph ────────────────────────────────────────────────────────

/// Import response — summary of what was added.
#[derive(serde::Serialize)]
pub struct ImportResult {
    pub nodes_added: usize,
    pub edges_added: usize,
    pub skipped_edges: usize,
    pub delta_size: usize,
}

/// Import via JSON body (Content-Type: application/json).
pub async fn handle_import_json(
    State(s): State<AppState>,
    Json(payload): Json<GraphExport>,
) -> Result<impl IntoResponse, ApiError> {
    apply_import(s, payload).await
}

/// Import via multipart file upload (Content-Type: multipart/form-data, field name: `file`).
/// Accepts both JSON and NDJSON files.
pub async fn handle_import_multipart(
    State(s): State<AppState>,
    mut multipart: Multipart,
) -> impl IntoResponse {
    // Extract the first field named "file"
    let mut raw: Option<Vec<u8>> = None;
    while let Ok(Some(field)) = multipart.next_field().await {
        if field.name() == Some("file") {
            match field.bytes().await {
                Ok(b) => { raw = Some(b.to_vec()); break; }
                Err(e) => {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(serde_json::json!({ "error": format!("failed to read file: {e}") })),
                    ).into_response();
                }
            }
        }
    }

    let bytes = match raw {
        Some(b) => b,
        None => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": "missing field: file" })),
            ).into_response();
        }
    };

    // Detect format: if first non-whitespace byte is `{` it may be JSON or NDJSON
    let text = match std::str::from_utf8(&bytes) {
        Ok(t) => t,
        Err(_) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": "file is not valid UTF-8" })),
            ).into_response();
        }
    };

    // Try full JSON first, then NDJSON
    let payload = if let Ok(p) = serde_json::from_str::<GraphExport>(text) {
        p
    } else {
        match parse_ndjson(text) {
            Ok(p) => p,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({ "error": format!("could not parse file: {e}") })),
                ).into_response();
            }
        }
    };

    apply_import(s, payload).await.into_response()
}

/// Parse NDJSON text into a `GraphExport`.
fn parse_ndjson(text: &str) -> Result<GraphExport, String> {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    let mut version = "1".to_string();
    let mut exported_at = String::new();

    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() { continue; }
        let record: NdjsonLine = serde_json::from_str(line)
            .map_err(|e| format!("invalid NDJSON line: {e}"))?;

        match record {
            NdjsonLine::Meta { version: v, exported_at: ea, .. } => {
                version = v;
                exported_at = ea;
            }
            NdjsonLine::Node { name, node_type, props, full_context, embed_context, image_url } => {
                nodes.push(ExportNode { name, node_type, props, full_context, embed_context, image_url });
            }
            NdjsonLine::Edge { from, to, edge_type, weight, full_context, embed_context } => {
                edges.push(ExportEdge { from, to, edge_type, weight, full_context, embed_context });
            }
        }
    }

    Ok(GraphExport {
        version,
        exported_at,
        stats: ExportStats { nodes: nodes.len(), edges: edges.len() },
        nodes,
        edges,
    })
}

/// Apply a parsed `GraphExport` to the live delta store.
///
/// Embeds text nodes via `/embed/text` (batched) and image nodes via
/// `/embed/image` (one call each), mirroring `/ingest/json`. A zero-length
/// vector here would later crash `VectorStore::write` with a dimension
/// mismatch during merge — see CHANGELOG for the incident this fixed.
async fn apply_import(s: AppState, payload: GraphExport) -> Result<impl IntoResponse, ApiError> {
    use crate::graph::csr::{EdgeInfo, NodeInfo};

    if !s.plugin.check_ready().await {
        return Err(ApiError::ServiceUnavailable("plugin not available".into()));
    }

    // We must resolve node names → IDs when adding edges.
    // Collect existing names from CSR + any names we just inserted.
    let mut name_to_id: std::collections::HashMap<String, u32> = {
        let graph = s.graph.read().await;
        graph
            .nodes
            .iter()
            .map(|n| (n.name.clone(), n.id))
            .collect()
    };

    // Skip nodes that already exist (by name) before spending embed calls on them.
    let new_nodes: Vec<ExportNode> = payload.nodes.into_iter()
        .filter(|n| !name_to_id.contains_key(&n.name))
        .collect();

    // Split into text-embeddable and image-embeddable groups, same as /ingest/json.
    let mut node_embed_texts:   Vec<String> = Vec::new();
    let mut text_node_indices:  Vec<usize>  = Vec::new();
    let mut image_node_indices: Vec<usize>  = Vec::new();

    for (i, n) in new_nodes.iter().enumerate() {
        if n.image_url.is_some() {
            image_node_indices.push(i);
        } else {
            node_embed_texts.push(
                n.embed_context.as_deref()
                    .filter(|s| !s.is_empty())
                    .or_else(|| if n.full_context.is_empty() { None } else { Some(n.full_context.as_str()) })
                    .unwrap_or(&n.name)
                    .to_string()
            );
            text_node_indices.push(i);
        }
    }

    let text_vecs = if node_embed_texts.is_empty() {
        vec![]
    } else {
        s.plugin.embed_chunked(node_embed_texts, EMBED_CHUNK).await
            .map_err(|e| ApiError::plugin("embed", e))?
    };

    // Images aren't batchable cheaply — one request each, same as /ingest/json.
    let mut image_vecs: Vec<Vec<f32>> = Vec::with_capacity(image_node_indices.len());
    for &ni in &image_node_indices {
        let url = new_nodes[ni].image_url.as_deref().unwrap_or("");
        let v = s.plugin.embed_image(url).await
            .map_err(|e| ApiError::plugin("embed_image", e))?;
        image_vecs.push(v);
    }

    // Merge back into a single ordered vec indexed by new_nodes position.
    let mut node_vecs: Vec<Vec<f32>> = vec![vec![]; new_nodes.len()];
    for (slot, &ni) in text_node_indices.iter().enumerate() {
        node_vecs[ni] = text_vecs.get(slot).cloned().unwrap_or_default();
    }
    for (slot, &ni) in image_node_indices.iter().enumerate() {
        node_vecs[ni] = image_vecs.get(slot).cloned().unwrap_or_default();
    }

    // Add nodes to delta with real embeddings.
    let mut nodes_added = 0usize;
    for (n, mut vec) in new_nodes.into_iter().zip(node_vecs) {
        let _ = normalise(&mut vec);
        let id = match s.delta.alloc_node_id() {
            Ok(id) => id,
            Err(e) => {
                tracing::warn!("import: ID space exhausted: {e}");
                break;
            }
        };
        let info = NodeInfo {
            id,
            external_id: format!("{}:{}", n.node_type, n.name),
            name: n.name.clone(),
            node_type: n.node_type,
            weight: 0.0,
            props: n.props,
            full_context: n.full_context,
            embed_context: n.embed_context,
            image_url: n.image_url,
        };
        s.delta.add_node(info, vec);
        name_to_id.insert(n.name, id);
        nodes_added += 1;
    }

    // Resolve edge endpoints; skip (don't embed) edges we can't resolve.
    let mut skipped_edges = 0usize;
    let resolvable_edges: Vec<ExportEdge> = payload.edges.into_iter()
        .filter(|e| {
            let ok = name_to_id.contains_key(&e.from) && name_to_id.contains_key(&e.to);
            if !ok { skipped_edges += 1; }
            ok
        })
        .collect();

    let edge_embed_texts: Vec<String> = resolvable_edges.iter()
        .map(|e| {
            e.embed_context.as_deref()
                .filter(|s| !s.is_empty())
                .or_else(|| if e.full_context.is_empty() { None } else { Some(e.full_context.as_str()) })
                .unwrap_or(&e.edge_type)
                .to_string()
        })
        .collect();

    let edge_vecs = if edge_embed_texts.is_empty() {
        vec![]
    } else {
        s.plugin.embed_chunked(edge_embed_texts, EMBED_CHUNK).await
            .map_err(|e| ApiError::plugin("embed relations", e))?
    };

    // Add edges to delta with real embeddings.
    let mut edges_added = 0usize;
    for (e, mut vec) in resolvable_edges.into_iter().zip(edge_vecs) {
        let _ = normalise(&mut vec);
        let info = EdgeInfo {
            from: name_to_id[&e.from],
            to: name_to_id[&e.to],
            edge_type: e.edge_type,
            weight: e.weight,
            full_context: e.full_context,
            embed_context: e.embed_context,
            edge_id: 0,
        };
        s.delta.add_edge(info, vec);
        edges_added += 1;
    }

    s.metrics.delta_size.set(s.delta.size() as u64);

    Ok((
        StatusCode::OK,
        Json(ImportResult {
            nodes_added,
            edges_added,
            skipped_edges,
            delta_size: s.delta.size(),
        }),
    ))
}
