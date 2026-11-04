# tests/test_retriever.py
from insightgraph.query.retriever import Retriever

class FakeVS:
    def query(self, text, k=5):
        return [{"chunk_id": "d1-0", "doc_id": "d1", "text": "Alice works at Acme"}]

class FakeGS:
    def __init__(self, names=("Alice", "Acme", "Globex")):
        self._names = list(names)
        self.hops_seen = None
    def node_names(self):
        return self._names
    def get_neighbors(self, name, hops=1):
        self.hops_seen = hops
        if name == "Acme":
            return [{"source": "Alice", "relation": "works_at", "target": "Acme", "chunk_id": "d1-0"}]
        return []

def test_links_entities_and_fuses_graph_facts():
    r = Retriever(FakeVS(), FakeGS())
    out = r.retrieve("What does Acme do?")
    assert "Acme" in out["linked_entities"]
    assert out["graph_facts"] == [
        {"source": "Alice", "relation": "works_at", "target": "Acme", "chunk_id": "d1-0"}
    ]
    assert out["text_chunks"][0]["chunk_id"] == "d1-0"

def test_no_entity_match_falls_back_to_vector_only():
    r = Retriever(FakeVS(), FakeGS())
    out = r.retrieve("Tell me something unrelated")
    assert out["linked_entities"] == []
    assert out["graph_facts"] == []
    assert len(out["text_chunks"]) == 1

def test_short_reference_links_long_canonical_name():
    # Canonical node names are the longest variant ("Acme Corporation"), but a
    # question typically uses a short form ("Acme"). Word-token linking must still
    # link it — raw substring matching would fail here.
    gs = FakeGS(names=["Acme Corporation"])
    r = Retriever(FakeVS(), gs)
    out = r.retrieve("Where is Acme headquartered?")
    assert out["linked_entities"] == ["Acme Corporation"]

def test_generic_suffix_token_does_not_link():
    # A question mentioning only the generic word "corporation" must NOT link
    # "Acme Corporation" (avoids false-positive graph facts).
    gs = FakeGS(names=["Acme Corporation"])
    r = Retriever(FakeVS(), gs)
    out = r.retrieve("What is a corporation?")
    assert out["linked_entities"] == []

def test_defaults_to_multi_hop():
    # The graph-aware core is multi-hop by default (config.GRAPH_HOPS).
    gs = FakeGS()
    Retriever(FakeVS(), gs).retrieve("What does Acme do?")
    assert gs.hops_seen == 2
