from insightgraph.models import Chunk
from insightgraph.ingestion.extractor import EntityExtractor

class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
    def generate(self, prompt, system="", format_json=False):
        self.calls += 1
        return self.responses.pop(0)

CHUNK = Chunk(chunk_id="d1-0", doc_id="d1", text="Alice works at Acme.", position=0)

def test_parses_entities_and_relations_and_tags_chunk_id():
    payload = '''{"entities":[{"name":"Alice","type":"person"},
        {"name":"Acme","type":"company"}],
        "relations":[{"source":"Alice","relation":"works_at","target":"Acme"}]}'''
    ex = EntityExtractor(FakeClient([payload])).extract(CHUNK)
    assert {e.name for e in ex.entities} == {"Alice", "Acme"}
    assert ex.entities[0].chunk_ids == ["d1-0"]
    assert ex.relations[0].chunk_id == "d1-0"

def test_invalid_type_is_dropped():
    payload = '{"entities":[{"name":"X","type":"animal"}],"relations":[]}'
    ex = EntityExtractor(FakeClient([payload])).extract(CHUNK)
    assert ex.entities == []

def test_malformed_json_retries_then_returns_empty():
    client = FakeClient(["not json", "still not json"])
    ex = EntityExtractor(client).extract(CHUNK)
    assert client.calls == 2
    assert ex.entities == [] and ex.relations == []

def test_non_string_fields_do_not_crash():
    # A live LLM sometimes emits non-string values (ints, nulls, nested objects).
    # These must be skipped, never crash the run (spec: resilient ingestion).
    payload = (
        '{"entities":[{"name":2019,"type":"concept"},'
        '{"name":"Acme","type":"company"}],'
        '"relations":[{"source":"Acme","relation":"founded","target":2010},'
        '{"source":"Alice","relation":"works_at","target":"Acme"}]}'
    )
    ex = EntityExtractor(FakeClient([payload])).extract(CHUNK)
    # only the valid string entity/relation survive; no exception raised
    assert {e.name for e in ex.entities} == {"Acme"}
    assert [(r.source, r.relation, r.target) for r in ex.relations] == [("Alice", "works_at", "Acme")]
