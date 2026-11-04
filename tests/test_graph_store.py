# tests/test_graph_store.py
from insightgraph.models import Entity, Relation
from insightgraph.stores.graph_store import GraphStore

def _seed():
    g = GraphStore()
    g.add_entity(Entity("Alice", "person", ["c1"]))
    g.add_entity(Entity("Acme", "company", ["c1"]))
    g.add_entity(Entity("Beta", "company", ["c2"]))
    g.add_relation(Relation("Alice", "works_at", "Acme", "c1"))
    g.add_relation(Relation("Acme", "acquired", "Beta", "c2"))
    return g

def test_neighbors_one_hop():
    g = _seed()
    facts = g.get_neighbors("Alice", hops=1)
    assert {"source": "Alice", "relation": "works_at", "target": "Acme", "chunk_id": "c1"} in facts

def test_neighbors_two_hops():
    g = _seed()
    facts = g.get_neighbors("Alice", hops=2)
    targets = {f["target"] for f in facts}
    assert "Beta" in targets

def test_neighbors_carry_chunk_id_for_citations():
    g = _seed()
    facts = g.get_neighbors("Alice", hops=1)
    assert all("chunk_id" in f for f in facts)

def test_duplicate_relation_not_added_twice():
    # Re-ingesting the same corpus must not accumulate duplicate parallel edges.
    g = GraphStore()
    g.add_entity(Entity("Alice", "person", ["c1"]))
    g.add_entity(Entity("Acme", "company", ["c1"]))
    g.add_relation(Relation("Alice", "works_at", "Acme", "c1"))
    g.add_relation(Relation("Alice", "works_at", "Acme", "c1"))
    assert len(g.all_edges()) == 1

def test_add_entity_merges_chunk_ids():
    g = GraphStore()
    g.add_entity(Entity("Acme", "company", ["c1"]))
    g.add_entity(Entity("Acme", "company", ["c2"]))
    assert set(g.get_entity("Acme")["chunk_ids"]) == {"c1", "c2"}

def test_save_load_roundtrip(tmp_path):
    g = _seed()
    p = str(tmp_path / "graph.pkl")
    g.save(p)
    g2 = GraphStore.load(p)
    assert g2.get_entity("Acme")["type"] == "company"
    assert len(g2.all_edges()) == 2
