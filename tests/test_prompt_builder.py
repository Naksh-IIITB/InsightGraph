# tests/test_prompt_builder.py
from insightgraph.query.prompt_builder import PromptBuilder

RETRIEVAL = {
    "text_chunks": [{"chunk_id": "d1-0", "doc_id": "d1", "text": "Alice works at Acme"}],
    "graph_facts": [{"source": "Alice", "relation": "works_at", "target": "Acme"}],
    "linked_entities": ["Acme"],
}

def test_prompt_contains_facts_chunks_and_question():
    system, prompt = PromptBuilder().build("Where does Alice work?", RETRIEVAL, [])
    assert "Alice works_at Acme" in prompt
    assert "Alice works at Acme" in prompt
    assert "d1" in prompt
    assert "Where does Alice work?" in prompt
    assert "i don't know" in system.lower()

def test_history_included():
    hist = [{"role": "user", "content": "Who is Alice?"},
            {"role": "assistant", "content": "A person."}]
    _, prompt = PromptBuilder().build("Where does she work?", RETRIEVAL, hist)
    assert "Who is Alice?" in prompt

def test_graph_fact_renders_source_doc_when_chunk_id_present():
    retrieval = {
        "text_chunks": [],
        "graph_facts": [{"source": "Alice", "relation": "works_at",
                         "target": "Acme", "chunk_id": "people-2"}],
        "linked_entities": ["Acme"],
    }
    _, prompt = PromptBuilder().build("Where does Alice work?", retrieval, [])
    assert "Alice works_at Acme [people]" in prompt
