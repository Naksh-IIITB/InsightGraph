"""Gold Q&A evaluation for InsightGraph.

Run: python tests/eval/gold_qa.py   (requires a live Ollama with the configured models)

Ingests corpus/, then asks a fixed set of questions with known-answer keywords and
prints PASS/FAIL per question plus a final score. This is the evidence artifact for
the write-up. The set includes relationship / multi-hop questions (marked "hop": True)
whose answers span two documents — the cases graph-aware RAG is meant to handle.
"""
import shutil

from insightgraph.llm.client import OllamaClient
from insightgraph.ingestion.loader import DocumentLoader
from insightgraph.ingestion.chunker import Chunker
from insightgraph.ingestion.extractor import EntityExtractor
from insightgraph.ingestion.resolver import EntityResolver
from insightgraph.ingestion.pipeline import IngestionPipeline
from insightgraph.stores.graph_store import GraphStore
from insightgraph.stores.vector_store import VectorStore
from insightgraph.query.retriever import Retriever
from insightgraph.query.prompt_builder import PromptBuilder
from insightgraph.query.conversation import ConversationManager
from insightgraph.query.answerer import Answerer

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


def main():
    client = OllamaClient()
    client.health_check()

    shutil.rmtree("./data_eval", ignore_errors=True)
    gs, vs = GraphStore(), VectorStore(client, persist_dir="./data_eval")
    pipe = IngestionPipeline(DocumentLoader(), Chunker(), EntityExtractor(client),
                             EntityResolver(), gs, vs)
    report = pipe.run("corpus", on_progress=print)
    print(f"\nIngest: {report}")
    print(f"Graph nodes: {gs.node_names()}\n")

    passed = hop_passed = hop_total = 0
    for item in GOLD:
        cm = ConversationManager(client)  # fresh context per question
        answerer = Answerer(client, Retriever(vs, gs), PromptBuilder(), cm)
        out = answerer.ask(item["q"])
        ok = item["expect"].lower() in out["answer"].lower()
        passed += ok
        if item.get("hop"):
            hop_total += 1
            hop_passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}]{' (multi-hop)' if item.get('hop') else ''} {item['q']}")
        print(f"    -> {out['answer']}")
        print(f"       sources: {out['citations']}  linked: {out['linked_entities']}")

    print(f"\nScore: {passed}/{len(GOLD)}   (multi-hop: {hop_passed}/{hop_total})")


if __name__ == "__main__":
    main()
