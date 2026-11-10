use linkingmem_core::{props, Direction, Error, LinkDb, NodeId, Props, Value};
use std::collections::BTreeMap;

fn tmp() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.lmem");
    (dir, path)
}

#[test]
fn insert_and_get_node() {
    let (_d, p) = tmp();
    let db = LinkDb::open(&p).unwrap();
    let tx = db.begin_write().unwrap();
    let id = tx
        .insert_node("memory", props! { "text" => "hello", "n" => 3 })
        .unwrap();
    tx.commit().unwrap();

    let rx = db.begin_read().unwrap();
    let n = rx.get_node(id).unwrap().unwrap();
    assert_eq!(n.label, "memory");
    assert_eq!(n.key, None);
    assert_eq!(n.props["text"].as_str(), Some("hello"));
    assert_eq!(n.props["n"].as_i64(), Some(3));
    assert_eq!(rx.node_count().unwrap(), 1);
    assert!(rx.get_node(NodeId(999)).unwrap().is_none());
}

#[test]
fn ids_start_at_one_and_are_never_reused() {
    let (_d, p) = tmp();
    let db = LinkDb::open(&p).unwrap();
    let tx = db.begin_write().unwrap();
    let a = tx.insert_node("x", props! {}).unwrap();
    assert_eq!(a, NodeId(1));
    tx.delete_node(a).unwrap();
    let b = tx.insert_node("x", props! {}).unwrap();
    assert_eq!(b, NodeId(2));
    tx.commit().unwrap();
}

#[test]
fn data_persists_across_reopen() {
    let (_d, p) = tmp();
    let (a, b, e);
    {
        let db = LinkDb::open(&p).unwrap();
        let tx = db.begin_write().unwrap();
        a = tx
            .upsert_node("k:a", "person", props! { "name" => "A" })
            .unwrap();
        b = tx.insert_node("person", props! { "name" => "B" }).unwrap();
        e = tx.insert_edge(a, b, "knows", 0.5, props! {}).unwrap();
        tx.commit().unwrap();
    }
    let db = LinkDb::open(&p).unwrap();
    let rx = db.begin_read().unwrap();
    assert_eq!(rx.get_node_by_key("k:a").unwrap().unwrap().id, a);
    assert_eq!(rx.get_edge(e).unwrap().unwrap().weight, 0.5);
    assert_eq!(rx.neighbors(a, Direction::Out).unwrap(), vec![b]);
    drop(rx);
    // counters survive reopen too
    let tx = db.begin_write().unwrap();
    let c = tx.insert_node("person", props! {}).unwrap();
    assert!(c.0 > b.0);
    tx.commit().unwrap();
}

#[test]
fn upsert_replaces_in_place_and_reindexes_label() {
    let (_d, p) = tmp();
    let db = LinkDb::open(&p).unwrap();
    let tx = db.begin_write().unwrap();
    let id1 = tx
        .upsert_node("entity:coffee", "entity", props! { "v" => 1 })
        .unwrap();
    let other = tx.insert_node("memory", props! {}).unwrap();
    tx.insert_edge(other, id1, "mentions", 1.0, props! {})
        .unwrap();
    let id2 = tx
        .upsert_node("entity:coffee", "drink", props! { "v" => 2 })
        .unwrap();
    assert_eq!(id1, id2);

    let n = tx.get_node(id1).unwrap().unwrap();
    assert_eq!(n.label, "drink");
    assert_eq!(n.key.as_deref(), Some("entity:coffee"));
    assert_eq!(n.props["v"].as_i64(), Some(2));
    assert!(tx.nodes_by_label("entity").unwrap().is_empty());
    assert_eq!(tx.nodes_by_label("drink").unwrap(), vec![id1]);
    // edges preserved
    assert_eq!(tx.neighbors(id1, Direction::In).unwrap(), vec![other]);
    assert_eq!(tx.node_count().unwrap(), 2);
    tx.commit().unwrap();
}

#[test]
fn edges_and_directions() {
    let (_d, p) = tmp();
    let db = LinkDb::open(&p).unwrap();
    let tx = db.begin_write().unwrap();
    let a = tx.insert_node("n", props! {}).unwrap();
    let b = tx.insert_node("n", props! {}).unwrap();
    let c = tx.insert_node("n", props! {}).unwrap();
    tx.insert_edge(a, b, "r", 1.0, props! {}).unwrap();
    tx.insert_edge(c, a, "r", 1.0, props! {}).unwrap();
    tx.insert_edge(a, a, "self", 1.0, props! {}).unwrap();
    tx.commit().unwrap();

    let rx = db.begin_read().unwrap();
    let mut out = rx.neighbors(a, Direction::Out).unwrap();
    out.sort();
    assert_eq!(out, vec![a, b]);
    let mut inn = rx.neighbors(a, Direction::In).unwrap();
    inn.sort();
    assert_eq!(inn, vec![a, c]);
    let mut both = rx.neighbors(a, Direction::Both).unwrap();
    both.sort();
    assert_eq!(both, vec![a, b, c], "self-loop reported once");
    assert_eq!(rx.edges(a, Direction::Both).unwrap().len(), 3);
    assert_eq!(rx.edge_count().unwrap(), 3);
}

#[test]
fn insert_edge_requires_existing_endpoints() {
    let (_d, p) = tmp();
    let db = LinkDb::open(&p).unwrap();
    let tx = db.begin_write().unwrap();
    let a = tx.insert_node("n", props! {}).unwrap();
    let err = tx
        .insert_edge(a, NodeId(42), "r", 1.0, props! {})
        .unwrap_err();
    assert!(matches!(err, Error::NodeNotFound(NodeId(42))));
}

#[test]
fn delete_node_cascades_edges() {
    let (_d, p) = tmp();
    let db = LinkDb::open(&p).unwrap();
    let tx = db.begin_write().unwrap();
    let a = tx.upsert_node("k:a", "n", props! {}).unwrap();
    let b = tx.insert_node("n", props! {}).unwrap();
    let c = tx.insert_node("n", props! {}).unwrap();
    tx.insert_edge(a, b, "r", 1.0, props! {}).unwrap();
    tx.insert_edge(c, a, "r", 1.0, props! {}).unwrap();
    tx.insert_edge(a, a, "self", 1.0, props! {}).unwrap();
    let keep = tx.insert_edge(b, c, "r", 1.0, props! {}).unwrap();

    assert!(tx.delete_node(a).unwrap());
    assert!(!tx.delete_node(a).unwrap());
    tx.commit().unwrap();

    let rx = db.begin_read().unwrap();
    assert!(rx.get_node(a).unwrap().is_none());
    assert!(rx.get_node_by_key("k:a").unwrap().is_none());
    assert_eq!(rx.nodes_by_label("n").unwrap(), vec![b, c]);
    assert_eq!(rx.edge_count().unwrap(), 1);
    assert!(rx.get_edge(keep).unwrap().is_some());
    assert_eq!(rx.neighbors(b, Direction::Both).unwrap(), vec![c]);
    assert_eq!(rx.neighbors(c, Direction::Both).unwrap(), vec![b]);
}

#[test]
fn delete_and_update_edge() {
    let (_d, p) = tmp();
    let db = LinkDb::open(&p).unwrap();
    let tx = db.begin_write().unwrap();
    let a = tx.insert_node("n", props! {}).unwrap();
    let b = tx.insert_node("n", props! {}).unwrap();
    let e = tx.insert_edge(a, b, "r", 1.0, props! {}).unwrap();
    tx.set_edge_weight(e, 0.25).unwrap();
    tx.set_edge_props(e, props! { "why" => "test" }).unwrap();
    let got = tx.get_edge(e).unwrap().unwrap();
    assert_eq!(
        (got.weight, got.props["why"].as_str()),
        (0.25, Some("test"))
    );

    assert!(tx.delete_edge(e).unwrap());
    assert!(!tx.delete_edge(e).unwrap());
    assert!(tx.neighbors(a, Direction::Out).unwrap().is_empty());
    assert!(tx.neighbors(b, Direction::In).unwrap().is_empty());
    tx.commit().unwrap();
}

#[test]
fn set_and_merge_node_props() {
    let (_d, p) = tmp();
    let db = LinkDb::open(&p).unwrap();
    let tx = db.begin_write().unwrap();
    let a = tx.insert_node("n", props! { "x" => 1, "y" => 2 }).unwrap();
    tx.merge_node_props(a, props! { "y" => 20, "z" => 30 })
        .unwrap();
    let n = tx.get_node(a).unwrap().unwrap();
    assert_eq!(n.props, props! { "x" => 1, "y" => 20, "z" => 30 });
    tx.set_node_props(a, props! { "only" => true }).unwrap();
    assert_eq!(
        tx.get_node(a).unwrap().unwrap().props,
        props! { "only" => true }
    );
    assert!(matches!(
        tx.set_node_props(NodeId(77), props! {}),
        Err(Error::NodeNotFound(_))
    ));
}

#[test]
fn rollback_on_abort_and_drop() {
    let (_d, p) = tmp();
    let db = LinkDb::open(&p).unwrap();

    let tx = db.begin_write().unwrap();
    tx.insert_node("n", props! {}).unwrap();
    tx.abort().unwrap();

    {
        let tx = db.begin_write().unwrap();
        tx.upsert_node("k", "n", props! {}).unwrap();
        // dropped without commit
    }

    let rx = db.begin_read().unwrap();
    assert_eq!(rx.node_count().unwrap(), 0);
    assert!(rx.get_node_by_key("k").unwrap().is_none());
}

#[test]
fn readers_see_a_consistent_snapshot() {
    let (_d, p) = tmp();
    let db = LinkDb::open(&p).unwrap();
    let tx = db.begin_write().unwrap();
    let a = tx.insert_node("n", props! {}).unwrap();
    tx.commit().unwrap();

    let old = db.begin_read().unwrap();
    let tx = db.begin_write().unwrap();
    tx.insert_node("n", props! {}).unwrap();
    tx.delete_node(a).unwrap();
    // uncommitted writes invisible
    assert_eq!(old.node_count().unwrap(), 1);
    tx.commit().unwrap();
    // still the old snapshot after commit
    assert!(old.get_node(a).unwrap().is_some());

    let new = db.begin_read().unwrap();
    assert!(new.get_node(a).unwrap().is_none());
    assert_eq!(new.node_count().unwrap(), 1);
}

#[test]
fn all_value_types_roundtrip() {
    let (_d, p) = tmp();
    let db = LinkDb::open(&p).unwrap();
    let mut nested = BTreeMap::new();
    nested.insert("k".to_string(), Value::from("v"));
    let props: Props = props! {
        "null" => Value::Null,
        "bool" => true,
        "int" => -7i64,
        "float" => 3.5f64,
        "str" => "xin chào",
        "bytes" => Value::Bytes(vec![0, 1, 255]),
        "list" => vec![1, 2, 3],
        "map" => Value::Map(nested),
        "opt" => Option::<i32>::None,
    };
    let tx = db.begin_write().unwrap();
    let id = tx.insert_node("n", props.clone()).unwrap();
    tx.commit().unwrap();
    assert_eq!(
        db.begin_read()
            .unwrap()
            .get_node(id)
            .unwrap()
            .unwrap()
            .props,
        props
    );
}

#[test]
fn shared_across_threads() {
    let (_d, p) = tmp();
    let db = std::sync::Arc::new(LinkDb::open(&p).unwrap());
    let handles: Vec<_> = (0..4)
        .map(|t| {
            let db = db.clone();
            std::thread::spawn(move || {
                for i in 0..25 {
                    let tx = db.begin_write().unwrap();
                    tx.upsert_node(&format!("t{t}:{i}"), "n", props! {})
                        .unwrap();
                    tx.commit().unwrap();
                    let _ = db.begin_read().unwrap().node_count().unwrap();
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(db.begin_read().unwrap().node_count().unwrap(), 100);
}
