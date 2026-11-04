# InsightGraph

Local, single-user knowledge-graph + **graph-aware RAG** over unstructured corporate
documents (PDF / Markdown / plain text). It reads a small curated corpus, extracts the
people, companies, and concepts it mentions into an interactive knowledge graph, and lets
you hold multi-turn conversations grounded in **both** the graph structure and the document
text. Everything runs on-device via [Ollama](https://ollama.com) — no cloud APIs.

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
a folder), click **Ingest**, and explore the graph and chat. No documents ship with the
project — bring your own.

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

Fusing the graph with the vector store *before* the model sees anything is the intellectual
core: it answers relationship questions spanning multiple documents ("who designed the GDPR
framework that Acme adopted?") that plain vector RAG handles poorly.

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
pytest -v                     # unit tests (LLM mocked)
python tests/eval/gold_qa.py  # gold Q&A evaluation — requires a live Ollama + a corpus
```

The evaluation ingests a `corpus/` folder and runs a fixed set of questions (including
multi-hop relationship questions) against a live model, printing PASS/FAIL per question and a
final score. No corpus ships with the project, so create a `corpus/` folder with your own
documents (matching the gold questions) before running the eval.
