"""Checks the evaluation itself, with the LLM mocked."""
import hashlib
import json

from insightgraph import config
from tests.eval import gold_qa


def _documents():
    return {p.name: p.read_text(encoding="utf-8") for p in gold_qa.CORPUS.glob("*.md")}


class FakeClient:
    """Extracts one fixed fact, embeds by hash, and always gives the same answer."""

    llm_model, embed_model = "fake-llm", "fake-embed"

    def __init__(self, answer):
        self.answer = answer

    def generate(self, prompt, system="", format_json=False):
        if format_json:
            return json.dumps({
                "entities": [{"name": "Acme Corporation", "type": "company"},
                             {"name": "Bob Smith", "type": "person"}],
                "relations": [{"source": "Bob Smith", "relation": "leads",
                               "target": "Acme Corporation"}],
            })
        return self.answer

    def embed(self, text):
        return [b / 255 for b in hashlib.sha256(text.encode()).digest()[:16]]


def test_corpus_contains_every_expected_answer():
    everything = " ".join(_documents().values()).lower()
    for item in gold_qa.GOLD:
        assert item["expect"].lower() in everything, item["q"]


def test_two_document_questions_cannot_be_answered_from_one():
    docs = _documents()
    # Each pair of facts lives in different files.
    for first, second in (
        ("adopted the Meridian Framework", "designed the Meridian Framework"),
        ("Bob Smith has been the chief executive", "nine years at Globex"),
        ("led by the head of Acme's privacy team", "leads the privacy team"),
    ):
        holders = [{n for n, text in docs.items() if fact in text} for fact in (first, second)]
        assert all(len(h) == 1 for h in holders) and holders[0] != holders[1]


def test_refusing_everything_passes_only_the_unanswerable_questions(tmp_path):
    result = gold_qa.run(FakeClient("I don\u2019t know based on these documents."), str(tmp_path))
    for score in result["scores"].values():
        assert score["one document"] == "0/6"
        assert score["two documents"] == "0/3"
        assert score["unanswerable"] == "2/2"


def test_vector_only_run_gets_no_graph_facts(tmp_path):
    seen = []

    class Recorder(FakeClient):
        def generate(self, prompt, system="", format_json=False):
            if not format_json:
                seen.append(prompt)
            return super().generate(prompt, system, format_json)

    gold_qa.run(Recorder("Acme"), str(tmp_path))
    half = len(seen) // 2
    assert any("leads Acme Corporation" in p for p in seen[:half])
    assert not any("leads Acme Corporation" in p for p in seen[half:])


def test_vector_search_cannot_simply_return_every_document():
    assert len(_documents()) > 2 * config.TOP_K
