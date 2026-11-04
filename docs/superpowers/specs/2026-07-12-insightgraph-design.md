# InsightGraph — Design Specification

**Date:** 2026-07-12
**Author:** Y. Sharma (2nd-year graduate student, solo)
**Status:** Approved design — ready for implementation planning

---

## 1. Overview

InsightGraph is a local, single-user Python application that reads unstructured
corporate documents (PDF, Markdown, plain text), builds an interactive **Knowledge
Graph** of the people, companies, and concepts it finds, and lets the user hold
**multi-turn conversations** with that data through a **graph-aware
Retrieval-Augmented Generation (RAG)** architecture.

The intellectual core of the project is that the knowledge graph and the chat are
**not two separate features**. They are built from the same extracted knowledge and
the chat retrieves from **both** the graph (structure — who connects to whom) and a
vector store (content — what the documents say). This "graph-aware RAG" answers
relationship questions that plain vector RAG handles poorly.

### Project goals (grading priorities, in order)
1. **AI/NLP depth** — genuinely good entity/relation extraction and graph-aware retrieval.
2. **A polished, working end-to-end product** — runs, demos well.
4. **Learning the full stack** — the author builds every layer; no black-box frameworks that hide internals.

### Constraints
- **Solo developer, ~1 month.** Scope is deliberately tight.
- **Fully local / offline.** No cloud APIs. LLM + embeddings run on-device via **Ollama**.
- **Hardware:** Mac M4, 16GB RAM — comfortably runs a 7–8B model (Llama 3.1 8B).
- **Corpus:** small and curated (~5–20 documents) to keep the iteration loop fast.

---

## 2. Technology Stack

| Layer | Choice | Rationale |
|---|---|---|
| Language | Python | Best ecosystem for every layer here; author is fluent. |
| LLM + embeddings | **Ollama** (Llama 3.1 8B) | Local, $0, private; strongest learning value (nothing hidden). |
| Document parsing | `pypdf`, stdlib for `.md`/`.txt` | Simple, well-understood. |
| Entity resolution | `rapidfuzz` | Fast fuzzy matching for deduplication. |
| Knowledge graph | **NetworkX**, behind a `GraphStore` wrapper | Right scale for a curated corpus; author writes the graph traversals directly (goal 4). Wrapper keeps a future Neo4j swap non-invasive. |
| Vector store | **ChromaDB** (embedded) | Zero-setup, in-process, persists to disk. |
| Graph visualization | `pyvis` | Renders an interactive graph inside Streamlit. |
| UI | **Streamlit** | Pure Python; interactive graph + chat without hand-written frontend. |
| Chat orchestration | **No framework** (hand-written) | Author controls and understands every retrieval/prompt step (goal 4). |

**Decision — NetworkX over Neo4j:** at the curated-corpus scale the demo behaves
identically, and Neo4j's setup + Cypher learning would consume 3–5 days of the month
on infrastructure rather than the graded AI work. All graph access goes through a thin
`GraphStore` interface so a Neo4j implementation could be dropped in later without
touching the rest of the app.

---

## 3. High-Level Architecture

Two pipelines over one shared corpus, plus a shared knowledge layer both read from.

```
                    ┌─────────────────────────┐
                    │   Documents (PDF/MD/TXT) │
                    └───────────┬─────────────┘
                                │
                    ┌───────────▼─────────────┐
                    │   INGESTION PIPELINE     │   (run once per corpus)
                    │  parse → chunk →         │
                    │  extract entities/rels → │
                    │  resolve → embed         │
                    └─────┬──────────────┬─────┘
                          │              │
              ┌───────────▼───┐   ┌──────▼──────────┐
              │  Knowledge     │   │  Vector Store    │
              │  Graph         │   │  (ChromaDB)      │
              │  (NetworkX)    │   │  chunks + embeds │
              └───────┬────────┘   └──────┬──────────┘
                      │                   │
                      └────────┬──────────┘
                               │  (graph-aware RAG reads BOTH)
                    ┌──────────▼───────────┐
                    │   QUERY PIPELINE      │   (per chat turn)
                    │  rewrite → retrieve   │
                    │  chunks + graph facts │
                    │  → prompt → LLM       │
                    └──────────┬───────────┘
                               │
                    ┌──────────▼───────────┐
                    │   STREAMLIT UI        │
                    │  graph view │ chat    │
                    └──────────────────────┘
```

- **Ingestion** runs once up front: loads documents, builds the graph + vector store,
  persists both to disk. Slow-ish on a local model; cached so restarts are instant.
- **Query** runs per chat turn: fast, reads the pre-built stores.

Everything runs locally — Ollama serves the LLM and embeddings; ChromaDB and NetworkX
persist to local files. No servers, no cloud.

---

## 4. Components

### 4.1 Ingestion Pipeline (run once per corpus)

**`DocumentLoader`** — Detects file type by extension; `pypdf` for PDFs, plain read for
`.md`/`.txt`. Output: `Document(doc_id, filename, raw_text)`. *One job: files → clean text.*

**`Chunker`** — Splits each document into overlapping chunks (~500–800 tokens, ~100
overlap). Output: `Chunk(chunk_id, doc_id, text, position)`. *One job: text → retrievable chunks.*

**`EntityExtractor`** (AI heart of ingestion) — For each chunk, sends a structured
prompt to Ollama requesting **JSON**: entities (`name`, `type` ∈ {person, company,
concept}) and relations (`source`, `relation`, `target`). Parses/validates the JSON;
retries once with a stricter prompt if malformed. Output tagged with source `chunk_id`
so every fact traces back to a citation. *One job: text → structured (entities, relations).*

**`EntityResolver`** (quality-maker) — Deduplicates entities across chunks/documents
("Acme", "Acme Corp", "ACME Inc." → one canonical node) via case/whitespace
normalization + fuzzy matching (`rapidfuzz`). Deliberately simple and swappable.
Output: canonical entities + mention→canonical-ID mapping. *One job: merge duplicates.*

**`KnowledgeGraphBuilder`** — Writes resolved entities as nodes and relations as edges
into the `GraphStore`. Each node stores canonical name, type, and source `chunk_id`s;
each edge stores its relation label + source chunk. In parallel, chunks are embedded
(Ollama) and written to ChromaDB. Persists both to disk.

**Data traceability principle:** every node and edge remembers which chunk produced it.
This is what enables chat citations and links the graph back to the vector store.

### 4.2 Query Pipeline (per chat turn)

**`GraphStore`** (shared) — Thin wrapper over NetworkX: `get_entity(name)`,
`get_neighbors(name, hops=1)`, `add_node/edge`, `save/load`. The only module that
touches NetworkX directly; the Neo4j-swap seam.

**`Retriever`** (where "graph-aware" lives) — Gathers context from **both** stores:
- (a) **Vector retrieval:** embed the question, query ChromaDB → top-k relevant chunks (*content*).
- (b) **Entity linking:** match question terms against known graph node names.
- (c) **Graph retrieval:** for each linked entity, pull neighbors + relations from `GraphStore` (*structure*).
- Output: `{text_chunks, graph_facts}`.

This is what plain RAG cannot do — answer relationship questions spanning multiple
documents (e.g. "who at Acme worked on GDPR?").

**`PromptBuilder`** — Assembles system instructions + retrieved chunks + graph facts
(rendered as readable triples, "Alice works at Acme") + conversation history + current
question. Instructs the model to **cite chunks used** and to say "I don't know" when the
context doesn't cover the question (grounding / anti-hallucination).

**`ConversationManager`** (multi-turn) — Holds chat history. Rewrites follow-up
questions into standalone ones before retrieval ("what about her role there?" + history
→ "what is Alice's role at Acme?") via a small LLM call. This is what makes multi-turn
retrieval actually work.

**`Answerer`** — Sends the prompt to Ollama; returns the answer + citations to the UI.

**Per-turn flow:**
```
question + history → ConversationManager (rewrite)
        → Retriever (vector chunks + graph facts)
        → PromptBuilder → Answerer (Ollama) → answer + citations
```

**Key design decision:** retrieval fuses vector + graph *before* the LLM sees anything.
That fusion is the project's intellectual core.

### 4.3 UI (Streamlit)

Single page, two zones side by side, plus a corpus control.

```
┌────────────────────────────────────────────────────────┐
│  InsightGraph                          [⚙ Load corpus]  │
├──────────────────────────────┬─────────────────────────┤
│   Interactive Knowledge      │  💬 Chat                  │
│   Graph  (pyvis)             │  transcript + citations   │
│   ● people ● companies       │                           │
│   ● concepts                 │  [ type a question... ]   │
│   click node → details       │                           │
│   drag / zoom / filter       │                           │
└──────────────────────────────┴─────────────────────────┘
```

- **Left — Graph view (`pyvis`):** nodes colored by type, sized by connection count;
  click a node → its relations + source documents; filter by type or search by name.
- **Right — Chat panel:** transcript with an input box; each answer shows **citations**.
- **Top — Corpus control:** pick a folder / upload files → runs ingestion with a progress
  indicator → graph and chat activate. Results cached to disk; reopening loads instantly.

**Deliberate simplifications:** ingestion is a one-shot button (not a live watcher);
single local user (no accounts). Graph-aware RAG only — no plain-vs-graph toggle.

---

## 5. Data Flow & Error Handling

**End-to-end flow:**
```
INGESTION (once):
  files → DocumentLoader → raw text → Chunker → chunks
        → EntityExtractor (Ollama) → raw entities+relations {tagged w/ chunk_id}
        → EntityResolver → canonical entities
        → KnowledgeGraphBuilder → NetworkX graph  ──┐
        → (chunks) → Ollama embeddings → ChromaDB ──┤ → saved to disk

QUERY (per turn):
  question + history → ConversationManager → standalone question
        → Retriever → {vector chunks} + {graph facts}
        → PromptBuilder → Answerer (Ollama) → answer + citations → UI
```

**Error handling:**

| Failure point | Handling |
|---|---|
| Malformed JSON from extractor | Validate; retry chunk once with stricter prompt; else skip + log. Never crash the run. |
| Unparseable / corrupt file | Skip; record in an ingest report shown in UI ("3 of 20 files failed"). |
| Ollama not running / model missing | Detect at startup; show the exact `ollama pull` command, not a stack trace. |
| Entity linking finds nothing | Fall back to vector-only retrieval for that turn. |
| Retrieval returns nothing relevant | Prompt instructs the model to answer "I don't know based on these documents." |
| Chunk has no entities | Normal — contributes chunks to the vector store, no graph nodes. Not an error. |

**Principles:**
1. **Ingestion is resilient, not all-or-nothing** — one bad file/chunk never kills the run; you always get a working graph from what succeeded plus a report of what failed.
2. **The chat degrades gracefully** — graph missing → vector-only; context missing → honest "I don't know." Never crashes on a weird question.

---

## 6. Testing Strategy

LLM output is non-deterministic, so: **test the deterministic plumbing hard; evaluate
the AI parts against a small fixed benchmark.**

**Layer 1 — Unit tests (no LLM, mocked; the bulk):**
- `Chunker` — chunk count, overlap correct, no text lost.
- `EntityResolver` — variants collapse to one; distinct entities stay distinct.
- `GraphStore` — add/query nodes+edges, `get_neighbors` correctness, save/load round-trip.
- `PromptBuilder` — fixed inputs → expected prompt structure.
- `DocumentLoader` — PDF/MD/TXT handled; corrupt file skipped, not fatal.

**Layer 2 — Component tests with the LLM (few, slower):**
- `EntityExtractor` on a hand-picked paragraph with known entities → asserts the obvious ones are found (fuzzy).
- `ConversationManager` rewrite → asserts resolved names appear in the rewrite.

**Layer 3 — Evaluation set (proof the AI works):**
- Gold Q&A set: ~8–10 questions over the curated corpus with known answers, including
  2–3 relationship questions only graph-aware RAG answers well.
- Run, eyeball, track correct/grounded rate. Doubles as write-up evidence.

**Layer 4 — Manual demo script:** a fixed sequence of clicks + questions, rehearsed so
nothing surprises the live presentation.

**Principle:** exhaustively test what you control (plumbing); *measure* what you don't
(the LLM) against a fixed benchmark. Don't chase determinism on model output.

---

## 7. Scope Summary

**In scope:** local Ollama LLM + embeddings; PDF/MD/TXT ingestion; LLM entity/relation
extraction; fuzzy entity resolution; NetworkX graph behind a `GraphStore` wrapper;
ChromaDB vector store; graph-aware fused retrieval; multi-turn question rewriting;
Streamlit UI with interactive graph + chat + citations; resilient ingestion; disk caching.

**Out of scope (YAGNI for a solo month):** cloud APIs; live-updating ingestion;
user accounts / multi-user; Neo4j (seam left open); plain-vs-graph toggle; large-scale
corpora; advanced GraphRAG (community summaries, deep multi-hop traversal).
