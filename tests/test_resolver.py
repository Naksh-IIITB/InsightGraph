# tests/test_resolver.py
from insightgraph.models import Entity, Relation
from insightgraph.ingestion.resolver import EntityResolver

def test_merges_variants_same_type():
    ents = [
        Entity("Acme", "company", ["c1"]),
        Entity("Acme Corp", "company", ["c2"]),
        Entity("ACME Inc", "company", ["c3"]),
        Entity("Alice", "person", ["c1"]),
    ]
    canon, _, alias = EntityResolver(threshold=80).resolve(ents, [])
    companies = [e for e in canon if e.type == "company"]
    assert len(companies) == 1
    assert set(companies[0].chunk_ids) == {"c1", "c2", "c3"}
    assert alias["Acme"] == companies[0].name

def test_distinct_entities_not_merged():
    ents = [Entity("Acme", "company", ["c1"]), Entity("Globex", "company", ["c2"])]
    canon, _, _ = EntityResolver(threshold=88).resolve(ents, [])
    assert len(canon) == 2

def test_relations_remapped_to_canonical():
    ents = [Entity("Acme", "company", ["c1"]), Entity("Acme Corp", "company", ["c2"])]
    rels = [Relation("Alice", "works_at", "Acme Corp", "c2")]
    _, remapped, _ = EntityResolver(threshold=80).resolve(ents, rels)
    assert remapped[0].target in ("Acme", "Acme Corp")
    assert len({e.name for e in EntityResolver(80).resolve(ents, [])[0]}) == 1
