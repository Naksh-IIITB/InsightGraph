from insightgraph.models import Document, Chunk, Entity, Relation, Extraction
from insightgraph import config

def test_models_construct():
    d = Document(doc_id="d1", filename="a.txt", raw_text="hello")
    c = Chunk(chunk_id="d1-0", doc_id="d1", text="hello", position=0)
    e = Entity(name="Acme", type="company", chunk_ids=["d1-0"])
    r = Relation(source="Alice", relation="works_at", target="Acme", chunk_id="d1-0")
    x = Extraction(entities=[e], relations=[r])
    assert d.doc_id == "d1"
    assert c.position == 0
    assert x.entities[0].type == "company"

def test_config_entity_types():
    assert config.ENTITY_TYPES == ("person", "company", "concept")
