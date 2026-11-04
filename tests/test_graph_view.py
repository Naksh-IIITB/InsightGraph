# tests/test_graph_view.py
from insightgraph.models import Entity, Relation
from insightgraph.stores.graph_store import GraphStore
from insightgraph.ui.graph_view import build_graph_html

def test_build_html_contains_nodes():
    g = GraphStore()
    g.add_entity(Entity("Alice", "person", ["c1"]))
    g.add_entity(Entity("Acme", "company", ["c1"]))
    g.add_relation(Relation("Alice", "works_at", "Acme", "c1"))
    html = build_graph_html(g)
    assert "Alice" in html
    assert "Acme" in html
    assert "works_at" in html
    assert "<html" in html.lower() or "<div" in html.lower()
