"""Gold Q&A evaluation for InsightGraph.

    python tests/eval/gold_qa.py

Needs a running Ollama with the configured models. Ingests tests/eval/corpus (invented
companies and people, so the model cannot know the answers already), asks the fixed
questions below, and saves the answers and the score in results/gold_qa.json.

Every question is asked twice: with the knowledge graph, and with vector search only.
That shows what the graph adds. Questions marked "hop" need facts from two documents.
A question passes when its expected keyword is in the answer, so read the saved answers
too: keyword matching cannot spot a sentence that contains the word and is still wrong.
"""
import json
import platform
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from insightgraph.ingestion.chunker import Chunker  # noqa: E402
from insightgraph.ingestion.extractor import EntityExtractor  # noqa: E402
from insightgraph.ingestion.loader import DocumentLoader  # noqa: E402
from insightgraph.ingestion.pipeline import IngestionPipeline  # noqa: E402
from insightgraph.ingestion.resolver import EntityResolver  # noqa: E402
from insightgraph.llm.client import OllamaClient  # noqa: E402
from insightgraph.query.answerer import Answerer  # noqa: E402
from insightgraph.query.conversation import ConversationManager  # noqa: E402
from insightgraph.query.prompt_builder import PromptBuilder  # noqa: E402
from insightgraph.query.retriever import Retriever  # noqa: E402
from insightgraph.stores.graph_store import GraphStore  # noqa: E402
from insightgraph.stores.vector_store import VectorStore  # noqa: E402

CORPUS = Path(__file__).resolve().parent / "corpus"
RESULTS = ROOT / "results" / "gold_qa.json"

GOLD = [
    {"q": "Where does Alice Johnson work?", "expect": "Acme"},
    {"q": "Who is the CEO of Acme Corporation?", "expect": "Bob Smith"},
    {"q": "What company did Acme Corporation acquire in 2019?", "expect": "Globex"},
    {"q": "What is Acme Corporation's flagship product?", "expect": "InsightSuite"},
    {"q": "Who is the CTO of Globex Systems?", "expect": "Carol Danvers"},
    {"q": "What team does Alice Johnson lead at Acme?", "expect": "privacy"},
    # relationship / multi-hop questions (answer spans two documents):
    {"q": "Who designed the GDPR compliance framework that Acme adopted?",
     "expect": "Alice", "hop": True},
    {"q": "The CEO of Acme previously worked at which company?",
     "expect": "Globex", "hop": True},
    {"q": "Who leads Project Northstar at Acme Corporation?",
     "expect": "Alice", "hop": True},
]

# The corpus does not say, so the only right answer is the refusal in the system prompt.
UNANSWERABLE = [
    "What is Bob Smith's salary?",
    "Who is the CEO of Initech?",
]
REFUSAL = "i don't know"


class VectorOnlyRetriever(Retriever):
    """The same retrieval with the graph facts removed."""

    def retrieve(self, question, **kwargs):
        return {**super().retrieve(question, **kwargs), "graph_facts": [], "linked_entities": []}


def normalise(text):
    return text.lower().replace("\u2019", "'")


def ask_all(client, retriever):
    rows = []
    questions = [(g["q"], g["expect"], g.get("hop", False)) for g in GOLD]
    questions += [(q, None, False) for q in UNANSWERABLE]
    for question, expect, hop in questions:
        # A fresh conversation each time, so earlier answers cannot help.
        answerer = Answerer(client, retriever, PromptBuilder(), ConversationManager(client))
        out = answerer.ask(question)
        refused = REFUSAL in normalise(out["answer"])
        passed = refused if expect is None else expect.lower() in out["answer"].lower() and not refused
        rows.append({
            "question": question,
            "expected": expect or "refuses to answer",
            "kind": "unanswerable" if expect is None else "two documents" if hop else "one document",
            "passed": passed,
            "answer": out["answer"].strip(),
            "sources": out["citations"],
        })
        print(f"  [{'PASS' if passed else 'FAIL'}] {question}\n         {out['answer'].strip()}")
    return rows


def tally(rows):
    kinds = ("one document", "two documents", "unanswerable")
    counts = {k: f"{sum(r['passed'] for r in rows if r['kind'] == k)}/"
                 f"{sum(r['kind'] == k for r in rows)}" for k in kinds}
    return {"total": f"{sum(r['passed'] for r in rows)}/{len(rows)}", **counts}


def run(client, work_dir):
    graph, vectors = GraphStore(), VectorStore(client, persist_dir=work_dir)
    pipeline = IngestionPipeline(DocumentLoader(), Chunker(), EntityExtractor(client),
                                 EntityResolver(), graph, vectors)
    report = pipeline.run(str(CORPUS), on_progress=print)
    runs = {}
    for name, retriever in (("graph + vector", Retriever(vectors, graph)),
                            ("vector only", VectorOnlyRetriever(vectors, graph))):
        print(f"\n{name}")
        runs[name] = ask_all(client, retriever)
    return {
        "date": date.today().isoformat(),
        "model": client.llm_model,
        "embedding_model": client.embed_model,
        "machine": platform.platform(),
        "documents": report.docs_loaded,
        "entities": report.entities,
        "relations": report.relations,
        "chunks_failed": report.chunks_failed,
        "scores": {name: tally(rows) for name, rows in runs.items()},
        "answers": runs,
    }


def main():
    client = OllamaClient()
    client.health_check()
    with tempfile.TemporaryDirectory() as work_dir:
        result = run(client, work_dir)
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\nScores")
    for name, score in result["scores"].items():
        print(f"  {name}: {score}")
    print(f"Saved to {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
