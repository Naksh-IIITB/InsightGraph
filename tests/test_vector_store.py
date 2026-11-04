# tests/test_vector_store.py
from insightgraph.models import Chunk
from insightgraph.stores.vector_store import VectorStore

class FakeClient:
    # deterministic 2-D embedding: [len, count of 'a']
    def embed(self, text):
        return [float(len(text)), float(text.lower().count("a"))]

def test_add_and_query_returns_nearest(tmp_path):
    vs = VectorStore(FakeClient(), persist_dir=str(tmp_path))
    vs.add_chunks([
        Chunk("d1-0", "d1", "aaaa", 0),
        Chunk("d1-1", "d1", "zzzzzzzzzzzzzzzz", 1),
    ])
    results = vs.query("aaaa", k=1)
    assert results[0]["chunk_id"] == "d1-0"
    assert results[0]["doc_id"] == "d1"
