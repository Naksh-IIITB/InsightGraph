# tests/test_pipeline.py
from insightgraph.models import Chunk, Entity, Relation, Extraction
from insightgraph.ingestion.pipeline import IngestionPipeline
from insightgraph.ingestion.resolver import EntityResolver
from insightgraph.stores.graph_store import GraphStore

class FakeLoader:
    def load_dir(self, path):
        from insightgraph.models import Document
        return [Document("d1", "d1.txt", "Alice works at Acme")], ["bad.pdf"]

class FakeChunker:
    def chunk(self, doc):
        return [Chunk("d1-0", "d1", "Alice works at Acme", 0)]

class FakeExtractor:
    def extract(self, chunk):
        return Extraction(
            entities=[Entity("Alice", "person", ["d1-0"]), Entity("Acme", "company", ["d1-0"])],
            relations=[Relation("Alice", "works_at", "Acme", "d1-0")],
        )

class FakeVectorStore:
    def __init__(self): self.added = []
    def add_chunks(self, chunks): self.added.extend(chunks)

def test_pipeline_populates_stores_and_reports():
    gs = GraphStore()
    vs = FakeVectorStore()
    pipe = IngestionPipeline(FakeLoader(), FakeChunker(), FakeExtractor(),
                             EntityResolver(), gs, vs)
    report = pipe.run("/whatever")
    assert report.docs_loaded == 1
    assert report.docs_failed == ["bad.pdf"]
    assert report.entities == 2
    assert report.relations == 1
    assert report.chunks_failed == 0
    assert gs.get_entity("Acme")["type"] == "company"
    assert len(vs.added) == 1


class BoomExtractor:
    def extract(self, chunk):
        raise RuntimeError("ollama timeout")

def test_extractor_exception_does_not_kill_run():
    # spec §5: a transient LLM error on one chunk is recorded, not fatal.
    gs = GraphStore()
    vs = FakeVectorStore()
    pipe = IngestionPipeline(FakeLoader(), FakeChunker(), BoomExtractor(),
                             EntityResolver(), gs, vs)
    report = pipe.run("/whatever")
    assert report.docs_loaded == 1
    assert report.chunks_failed == 1
    assert report.entities == 0
    # chunk still embedded despite extraction failing
    assert len(vs.added) == 1


class BoomVectorStore:
    def add_chunks(self, chunks):
        raise RuntimeError("embed failed")

def test_embedding_exception_does_not_kill_run():
    gs = GraphStore()
    vs = BoomVectorStore()
    pipe = IngestionPipeline(FakeLoader(), FakeChunker(), FakeExtractor(),
                             EntityResolver(), gs, vs)
    report = pipe.run("/whatever")
    assert report.chunks_failed == 1
    # graph still populated from the successful extraction
    assert gs.get_entity("Acme")["type"] == "company"
