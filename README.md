# InsightGraph

Local, single-user knowledge-graph + **graph-aware RAG** over unstructured corporate
documents (PDF / Markdown / plain text). It reads a small curated corpus, extracts the
people, companies, and concepts it mentions into an interactive knowledge graph, and lets
you hold multi-turn conversations grounded in **both** the graph structure and the document
text. Everything runs on-device via [Ollama](https://ollama.com) — no cloud APIs.

![InsightGraph answering a question whose answer spans two documents](docs/app.png)

*The evaluation documents loaded in the app. They describe invented companies and people.*

## Quick start

**Prerequisites:** [Python 3.11+](https://www.python.org/downloads/) and
[Ollama](https://ollama.com/download) installed. Everything else is automatic.

- **macOS / Linux:**
  ```bash
  ./run.sh
  ```
- **Windows:** double-click `run.bat` (or run it from a terminal).

The launcher creates a virtual environment, installs all dependencies, downloads the
required Ollama models on first run (`llama3.1:8b` + `nomic-embed-text`), and opens the app
in your browser at <http://localhost:8501>.

Then, in the app: **upload your own** `.txt` / `.md` / `.pdf` files (or point the sidebar at
a folder), click **Ingest**, and explore the graph and chat. To try it without your own files,
use the sample notes in `ingest_docs_sample/`.

<details>
<summary>Manual setup (if you prefer not to use the launcher)</summary>

```bash
ollama pull llama3.1:8b && ollama pull nomic-embed-text   # once
python -m venv .venv && source .venv/bin/activate         # .venv\Scripts\activate on Windows
pip install -r requirements.txt
streamlit run insightgraph/ui/app.py
```
</details>

## How it works

Two pipelines over one shared knowledge layer:

**Ingestion (run once per corpus).** `DocumentLoader` reads the files → `Chunker` splits
them into overlapping passages → `EntityExtractor` prompts the LLM for JSON entities
(`person` / `company` / `concept`) and relations per chunk → `EntityResolver` deduplicates
name variants via fuzzy matching → the resolved entities/relations are written into a
`GraphStore` (NetworkX) while the chunks are embedded and stored in a `VectorStore`
(ChromaDB). Every node, edge, and chunk remembers the `chunk_id` it came from, so answers
can cite their sources. Ingestion is resilient: a corrupt file or a malformed LLM response
is skipped and reported, never crashing the run.

**Query (per chat turn).** `ConversationManager` rewrites a follow-up into a standalone
question using the chat history → `Retriever` fuses **vector retrieval** (top-k relevant
chunks — *content*) with **graph retrieval** (neighbors of entities linked in the question —
*structure*) → `PromptBuilder` assembles the graph facts, chunks, history, and question into
one grounded prompt → `Answerer` calls the LLM and returns the answer plus citations.

The idea behind using both is that links in the graph can connect facts from different documents
("who designed the GDPR framework that Acme adopted?"). See [Result](#result) for how that has
tested so far.

## Architecture

See [`docs/superpowers/specs/2026-07-12-insightgraph-design.md`](docs/superpowers/specs/2026-07-12-insightgraph-design.md)
for the full design (architecture diagram, component contracts, error-handling matrix, and
scope). Key defaults live in [`insightgraph/config.py`](insightgraph/config.py): local Ollama
at `localhost:11434`, `llama3.1:8b` for generation, `nomic-embed-text` for embeddings,
~700-token chunks with 100 overlap, top-k = 5. All NetworkX access is confined to
`GraphStore` so a different graph backend (e.g. Neo4j) could be swapped in without touching
the rest of the app.

## Testing

Deterministic plumbing is unit-tested with the LLM mocked; the AI behaviour is measured
against a fixed benchmark.

```bash
pytest            # unit tests, with the LLM mocked
./run_eval.sh     # gold Q&A evaluation, with the real models through Ollama
```

The evaluation ingests 14 short documents about invented companies in
[`tests/eval/corpus`](tests/eval/corpus) and asks 11 questions:

- **6** that one document answers
- **3** that need facts from two documents
- **2** that the documents do not answer, where the right response is to say so

Every question is asked with the knowledge graph and again with vector search only, so the
result shows whether the graph helps. Answers and scores are saved to `results/gold_qa.json`.

### Result

Llama 3.1 8B, one run on 1 January 2027:

| Questions | Graph + vector | Vector only |
| --- | --- | --- |
| Answered by one document | 6 / 6 | 6 / 6 |
| Needing two documents | 2 / 3 | 3 / 3 |
| Not answerable from the documents | 2 / 2 | 2 / 2 |
| **Total** | **10 / 11** | **11 / 11** |

**The graph did not help on this test.** Its one miss was "Who leads Project Northstar?": it
answered "the head of Acme's privacy team", which is true, but did not go on to name her. With
one run and 11 questions, a difference of one is too small to say that either method is better.

What this points to next:

- **A harder test.** With 14 short documents, vector search alone finds the right passages. The
  graph has more room to help on a larger collection with longer chains of facts.
- **Fewer graph facts per question.** Following links two steps out from a central company pulls
  in most of the graph. It also makes the app list nearly every document as a source, as the
  screenshot shows.

A question passes if its answer contains the expected keyword, so read the
[saved answers](results/gold_qa.json) as well as the score. To repeat the run without using your
own computer, start the "Gold evaluation" workflow from the Actions tab.
