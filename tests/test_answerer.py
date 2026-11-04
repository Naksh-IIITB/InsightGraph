# tests/test_answerer.py
from insightgraph.query.answerer import Answerer
from insightgraph.query.prompt_builder import PromptBuilder
from insightgraph.query.conversation import ConversationManager

class FakeClient:
    def generate(self, prompt, system="", format_json=False):
        return "Alice works at Acme [d1]."

class FakeRetriever:
    def retrieve(self, question, k=5, hops=1):
        return {
            "text_chunks": [{"chunk_id": "d1-0", "doc_id": "d1", "text": "Alice works at Acme"}],
            "graph_facts": [{"source": "Alice", "relation": "works_at", "target": "Acme"}],
            "linked_entities": ["Acme"],
        }

def test_ask_returns_answer_and_citations_and_records_history():
    cm = ConversationManager(FakeClient())
    ans = Answerer(FakeClient(), FakeRetriever(), PromptBuilder(), cm)
    out = ans.ask("Where does Alice work?")
    assert "Acme" in out["answer"]
    assert out["citations"] == ["d1"]
    assert len(cm.history) == 2
    assert cm.history[0]["role"] == "user"
    assert cm.history[1]["role"] == "assistant"


class GraphOnlyRetriever:
    # No vector chunks; the answer is grounded purely in a graph fact.
    def retrieve(self, question, k=5, hops=2):
        return {
            "text_chunks": [],
            "graph_facts": [{"source": "Alice", "relation": "works_at",
                             "target": "Acme", "chunk_id": "people-3"}],
            "linked_entities": ["Acme"],
        }

def test_graph_fact_source_included_in_citations():
    cm = ConversationManager(FakeClient())
    ans = Answerer(FakeClient(), GraphOnlyRetriever(), PromptBuilder(), cm)
    out = ans.ask("Where does Alice work?")
    # citation derived from the graph fact's chunk_id even with no vector chunks
    assert out["citations"] == ["people"]
