# InsightGraph Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local Python app that ingests unstructured documents into a knowledge graph and answers multi-turn questions using graph-aware RAG, presented through a Streamlit UI.

**Architecture:** Two pipelines over a shared knowledge layer. An ingestion pipeline (loader → chunker → LLM extractor → resolver → graph+vector builder) runs once and persists to disk. A query pipeline (rewrite → fused vector+graph retrieval → prompt → LLM) runs per chat turn. All AI runs locally via Ollama.

**Tech Stack:** Python 3.11+, Ollama (Llama 3.1 8B), ChromaDB, NetworkX, pyvis, rapidfuzz, pypdf, Streamlit, pytest.

## Global Constraints

- **Python version:** 3.11 or higher.
- **Fully local:** no cloud APIs; all LLM + embedding calls go through Ollama at `http://localhost:11434`.
- **LLM model:** `llama3.1:8b`. **Embedding model:** `nomic-embed-text`.
- **Entity types:** exactly three — `person`, `company`, `concept`.
- **Traceability:** every entity, relation, and chunk carries its source `chunk_id`.
- **Resilience:** ingestion never crashes on one bad file/chunk — skip and log.
- **No framework for chat orchestration:** retrieval and prompt logic are hand-written.
- **All graph access goes through `GraphStore`** — no other module imports `networkx`.
- **Test runner:** `pytest`. LLM is mocked in unit tests.

---

## File Structure

```
insightgraph/
├── config.py                 # constants: model names, chunk sizes, paths, thresholds
├── models.py                 # dataclasses: Document, Chunk, Entity, Relation, Extraction
├── llm/
│   ├── client.py             # OllamaClient: generate() + embed(), startup health check
├── ingestion/
│   ├── loader.py             # DocumentLoader
│   ├── chunker.py            # Chunker
│   ├── extractor.py          # EntityExtractor (LLM)
│   ├── resolver.py           # EntityResolver (fuzzy dedup)
│   └── pipeline.py           # IngestionPipeline: orchestrates + reports
├── stores/
│   ├── graph_store.py        # GraphStore (NetworkX wrapper) — sole networkx importer
│   └── vector_store.py       # VectorStore (ChromaDB wrapper)
├── query/
│   ├── retriever.py          # Retriever: fused vector + graph retrieval
│   ├── prompt_builder.py     # PromptBuilder
│   ├── conversation.py       # ConversationManager (multi-turn rewrite)
│   └── answerer.py           # Answerer: orchestrates a chat turn
├── ui/
│   ├── app.py                # Streamlit entrypoint
│   └── graph_view.py         # pyvis rendering helpers
tests/
├── conftest.py               # shared fixtures + fake Ollama
├── test_loader.py
├── test_chunker.py
├── test_extractor.py
├── test_resolver.py
├── test_graph_store.py
├── test_vector_store.py
├── test_retriever.py
├── test_prompt_builder.py
├── test_conversation.py
└── eval/
    └── gold_qa.py            # evaluation Q&A set + runner
pyproject.toml
README.md
```

**Build order rationale:** foundations (config, models, LLM client, stores) → ingestion components → ingestion orchestration → query components → query orchestration → UI → evaluation. Each task is independently testable.

---

## Task 0: Project scaffolding

**Files:**
- Create: `pyproject.toml`, `README.md`, `insightgraph/__init__.py`, `tests/__init__.py`

**Interfaces:**
- Consumes: nothing.
- Produces: an installable package `insightgraph` with `pytest` runnable.

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[project]
name = "insightgraph"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "pypdf>=4.0",
    "chromadb>=0.5",
    "networkx>=3.2",
    "pyvis>=0.3.2",
    "rapidfuzz>=3.6",
    "streamlit>=1.35",
    "requests>=2.31",
]

[project.optional-dependencies]
dev = ["pytest>=8.0"]

[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]
```

- [ ] **Step 2: Create empty package files**

Create `insightgraph/__init__.py` and `tests/__init__.py` as empty files.

- [ ] **Step 3: Create `README.md`**

```markdown
# InsightGraph

Local knowledge-graph + graph-aware RAG over unstructured documents.

## Setup
1. Install [Ollama](https://ollama.com) and pull models:
   `ollama pull llama3.1:8b && ollama pull nomic-embed-text`
2. `pip install -e ".[dev]"`
3. `streamlit run insightgraph/ui/app.py`
```

- [ ] **Step 4: Install and verify**

Run: `pip install -e ".[dev]" && pytest`
Expected: pytest runs, "no tests ran" (exit 5) — dependencies installed cleanly.

- [ ] **Step 5: Commit**

```bash
git init && git add -A
git commit -m "chore: project scaffolding"
```

---

## Task 1: Config and data models

**Files:**
- Create: `insightgraph/config.py`, `insightgraph/models.py`
- Test: `tests/test_models.py`

**Interfaces:**
- Produces:
  - `config`: `LLM_MODEL="llama3.1:8b"`, `EMBED_MODEL="nomic-embed-text"`, `OLLAMA_URL="http://localhost:11434"`, `CHUNK_SIZE=700`, `CHUNK_OVERLAP=100`, `RESOLVE_THRESHOLD=88`, `TOP_K=5`, `DATA_DIR="./data"`, `ENTITY_TYPES=("person","company","concept")`.
  - `Document(doc_id: str, filename: str, raw_text: str)`
  - `Chunk(chunk_id: str, doc_id: str, text: str, position: int)`
  - `Entity(name: str, type: str, chunk_ids: list[str])`
  - `Relation(source: str, relation: str, target: str, chunk_id: str)`
  - `Extraction(entities: list[Entity], relations: list[Relation])`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_models.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_models.py -v`
Expected: FAIL with `ModuleNotFoundError: insightgraph.models`.

- [ ] **Step 3: Write `insightgraph/config.py`**

```python
OLLAMA_URL = "http://localhost:11434"
LLM_MODEL = "llama3.1:8b"
EMBED_MODEL = "nomic-embed-text"

CHUNK_SIZE = 700          # approx tokens per chunk
CHUNK_OVERLAP = 100
RESOLVE_THRESHOLD = 88    # rapidfuzz score (0-100) to merge entities
TOP_K = 5                 # vector results per query

DATA_DIR = "./data"       # persisted graph + chroma live here
ENTITY_TYPES = ("person", "company", "concept")
```

- [ ] **Step 4: Write `insightgraph/models.py`**

```python
from dataclasses import dataclass, field

@dataclass
class Document:
    doc_id: str
    filename: str
    raw_text: str

@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    position: int

@dataclass
class Entity:
    name: str
    type: str
    chunk_ids: list[str] = field(default_factory=list)

@dataclass
class Relation:
    source: str
    relation: str
    target: str
    chunk_id: str

@dataclass
class Extraction:
    entities: list[Entity] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_models.py -v`
Expected: PASS (2 tests).

- [ ] **Step 6: Commit**

```bash
git add insightgraph/config.py insightgraph/models.py tests/test_models.py
git commit -m "feat: config constants and core data models"
```

---

## Task 2: Ollama client with health check

**Files:**
- Create: `insightgraph/llm/__init__.py`, `insightgraph/llm/client.py`
- Test: `tests/test_llm_client.py`

**Interfaces:**
- Consumes: `config`.
- Produces:
  - `OllamaClient(url=config.OLLAMA_URL)` with:
    - `.generate(prompt: str, system: str = "", format_json: bool = False) -> str`
    - `.embed(text: str) -> list[float]`
    - `.health_check() -> None` — raises `OllamaUnavailable` with an actionable message if the server or a required model is missing.
  - Exception `OllamaUnavailable(Exception)`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_llm_client.py
import pytest
from insightgraph.llm.client import OllamaClient, OllamaUnavailable

class FakeResp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status
    def json(self):
        return self._payload
    def raise_for_status(self):
        if self.status_code >= 400:
            raise Exception("http error")

def test_generate_returns_text(monkeypatch):
    client = OllamaClient()
    monkeypatch.setattr(client._session, "post",
        lambda url, json, timeout: FakeResp({"response": "hi there"}))
    assert client.generate("say hi") == "hi there"

def test_embed_returns_vector(monkeypatch):
    client = OllamaClient()
    monkeypatch.setattr(client._session, "post",
        lambda url, json, timeout: FakeResp({"embedding": [0.1, 0.2, 0.3]}))
    assert client.embed("hello") == [0.1, 0.2, 0.3]

def test_health_check_raises_when_server_down(monkeypatch):
    client = OllamaClient()
    def boom(url, timeout):
        raise ConnectionError("refused")
    monkeypatch.setattr(client._session, "get", boom)
    with pytest.raises(OllamaUnavailable) as exc:
        client.health_check()
    assert "ollama" in str(exc.value).lower()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_llm_client.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Write `insightgraph/llm/__init__.py`** (empty file)

- [ ] **Step 4: Write `insightgraph/llm/client.py`**

```python
import requests
from insightgraph import config

class OllamaUnavailable(Exception):
    pass

class OllamaClient:
    def __init__(self, url: str = config.OLLAMA_URL,
                 llm_model: str = config.LLM_MODEL,
                 embed_model: str = config.EMBED_MODEL):
        self.url = url.rstrip("/")
        self.llm_model = llm_model
        self.embed_model = embed_model
        self._session = requests.Session()

    def generate(self, prompt: str, system: str = "", format_json: bool = False) -> str:
        body = {
            "model": self.llm_model,
            "prompt": prompt,
            "system": system,
            "stream": False,
        }
        if format_json:
            body["format"] = "json"
        resp = self._session.post(f"{self.url}/api/generate", json=body, timeout=300)
        resp.raise_for_status()
        return resp.json()["response"]

    def embed(self, text: str) -> list[float]:
        resp = self._session.post(
            f"{self.url}/api/embeddings",
            json={"model": self.embed_model, "prompt": text},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["embedding"]

    def health_check(self) -> None:
        try:
            resp = self._session.get(f"{self.url}/api/tags", timeout=5)
            resp.raise_for_status()
        except Exception as e:
            raise OllamaUnavailable(
                "Cannot reach Ollama at "
                f"{self.url}. Start it with `ollama serve`."
            ) from e
        names = {m["name"] for m in resp.json().get("models", [])}
        for model in (self.llm_model, self.embed_model):
            if not any(n.startswith(model) for n in names):
                raise OllamaUnavailable(
                    f"Model '{model}' not installed. Run: ollama pull {model}"
                )
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_llm_client.py -v`
Expected: PASS (3 tests).

- [ ] **Step 6: Commit**

```bash
git add insightgraph/llm tests/test_llm_client.py
git commit -m "feat: Ollama client with generate, embed, and health check"
```

---

## Task 3: DocumentLoader

**Files:**
- Create: `insightgraph/ingestion/__init__.py`, `insightgraph/ingestion/loader.py`
- Test: `tests/test_loader.py`

**Interfaces:**
- Consumes: `Document` from `models`.
- Produces: `DocumentLoader().load_dir(path: str) -> tuple[list[Document], list[str]]` returning `(documents, failed_filenames)`. Supports `.pdf`, `.md`, `.txt`. `doc_id` = filename stem. A file that fails to parse goes to `failed_filenames`, not into `documents`, and never raises.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_loader.py
from insightgraph.ingestion.loader import DocumentLoader

def test_loads_txt_and_md(tmp_path):
    (tmp_path / "a.txt").write_text("hello world")
    (tmp_path / "b.md").write_text("# title\nbody")
    docs, failed = DocumentLoader().load_dir(str(tmp_path))
    texts = {d.filename: d.raw_text for d in docs}
    assert "a.txt" in texts and "hello world" in texts["a.txt"]
    assert "b.md" in texts
    assert failed == []

def test_corrupt_pdf_is_skipped_not_fatal(tmp_path):
    (tmp_path / "good.txt").write_text("ok")
    (tmp_path / "broken.pdf").write_bytes(b"not a real pdf")
    docs, failed = DocumentLoader().load_dir(str(tmp_path))
    assert any(d.filename == "good.txt" for d in docs)
    assert "broken.pdf" in failed
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_loader.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Write `insightgraph/ingestion/__init__.py`** (empty file)

- [ ] **Step 4: Write `insightgraph/ingestion/loader.py`**

```python
import os
from pypdf import PdfReader
from insightgraph.models import Document

class DocumentLoader:
    SUPPORTED = {".txt", ".md", ".pdf"}

    def load_dir(self, path: str) -> tuple[list[Document], list[str]]:
        documents, failed = [], []
        for name in sorted(os.listdir(path)):
            ext = os.path.splitext(name)[1].lower()
            if ext not in self.SUPPORTED:
                continue
            full = os.path.join(path, name)
            try:
                text = self._read(full, ext)
                if not text.strip():
                    failed.append(name)
                    continue
                documents.append(Document(
                    doc_id=os.path.splitext(name)[0],
                    filename=name,
                    raw_text=text,
                ))
            except Exception:
                failed.append(name)
        return documents, failed

    def _read(self, full: str, ext: str) -> str:
        if ext == ".pdf":
            reader = PdfReader(full)
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        with open(full, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_loader.py -v`
Expected: PASS (2 tests).

- [ ] **Step 6: Commit**

```bash
git add insightgraph/ingestion/__init__.py insightgraph/ingestion/loader.py tests/test_loader.py
git commit -m "feat: DocumentLoader for pdf/md/txt with resilient skipping"
```

---

## Task 4: Chunker

**Files:**
- Create: `insightgraph/ingestion/chunker.py`
- Test: `tests/test_chunker.py`

**Interfaces:**
- Consumes: `Document`, `Chunk` from `models`; `config.CHUNK_SIZE`, `config.CHUNK_OVERLAP`.
- Produces: `Chunker(size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP).chunk(doc: Document) -> list[Chunk]`. Uses word-based sizing (1 word ≈ 1 token approximation). `chunk_id` = `f"{doc.doc_id}-{position}"`. Consecutive chunks overlap by `overlap` words. No words are dropped.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_chunker.py
from insightgraph.models import Document
from insightgraph.ingestion.chunker import Chunker

def test_chunks_cover_all_words_with_overlap():
    words = " ".join(str(i) for i in range(1000))
    doc = Document(doc_id="d1", filename="d1.txt", raw_text=words)
    chunks = Chunker(size=300, overlap=50).chunk(doc)
    assert len(chunks) > 1
    assert chunks[0].chunk_id == "d1-0"
    assert chunks[1].position == 1
    # overlap: last 50 words of chunk 0 begin chunk 1
    tail = chunks[0].text.split()[-50:]
    head = chunks[1].text.split()[:50]
    assert tail == head

def test_short_doc_single_chunk():
    doc = Document(doc_id="d2", filename="d2.txt", raw_text="just a few words")
    chunks = Chunker(size=300, overlap=50).chunk(doc)
    assert len(chunks) == 1
    assert chunks[0].text == "just a few words"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_chunker.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Write `insightgraph/ingestion/chunker.py`**

```python
from insightgraph import config
from insightgraph.models import Document, Chunk

class Chunker:
    def __init__(self, size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP):
        if overlap >= size:
            raise ValueError("overlap must be smaller than size")
        self.size = size
        self.overlap = overlap

    def chunk(self, doc: Document) -> list[Chunk]:
        words = doc.raw_text.split()
        if not words:
            return []
        step = self.size - self.overlap
        chunks, position, start = [], 0, 0
        while start < len(words):
            piece = words[start:start + self.size]
            chunks.append(Chunk(
                chunk_id=f"{doc.doc_id}-{position}",
                doc_id=doc.doc_id,
                text=" ".join(piece),
                position=position,
            ))
            if start + self.size >= len(words):
                break
            start += step
            position += 1
        return chunks
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_chunker.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add insightgraph/ingestion/chunker.py tests/test_chunker.py
git commit -m "feat: word-based Chunker with overlap"
```

---

## Task 5: EntityExtractor

**Files:**
- Create: `insightgraph/ingestion/extractor.py`
- Test: `tests/test_extractor.py`

**Interfaces:**
- Consumes: `OllamaClient`, `Chunk`, `Entity`, `Relation`, `Extraction`, `config.ENTITY_TYPES`.
- Produces: `EntityExtractor(client).extract(chunk: Chunk) -> Extraction`. Calls `client.generate(..., format_json=True)`, parses JSON, validates entity `type` is in `ENTITY_TYPES` (drops others), tags every entity/relation with `chunk.chunk_id`. On JSON parse failure, retries once with a stricter instruction; if still bad, returns an empty `Extraction` (never raises).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_extractor.py
from insightgraph.models import Chunk
from insightgraph.ingestion.extractor import EntityExtractor

class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
    def generate(self, prompt, system="", format_json=False):
        self.calls += 1
        return self.responses.pop(0)

CHUNK = Chunk(chunk_id="d1-0", doc_id="d1", text="Alice works at Acme.", position=0)

def test_parses_entities_and_relations_and_tags_chunk_id():
    payload = '''{"entities":[{"name":"Alice","type":"person"},
        {"name":"Acme","type":"company"}],
        "relations":[{"source":"Alice","relation":"works_at","target":"Acme"}]}'''
    ex = EntityExtractor(FakeClient([payload])).extract(CHUNK)
    assert {e.name for e in ex.entities} == {"Alice", "Acme"}
    assert ex.entities[0].chunk_ids == ["d1-0"]
    assert ex.relations[0].chunk_id == "d1-0"

def test_invalid_type_is_dropped():
    payload = '{"entities":[{"name":"X","type":"animal"}],"relations":[]}'
    ex = EntityExtractor(FakeClient([payload])).extract(CHUNK)
    assert ex.entities == []

def test_malformed_json_retries_then_returns_empty():
    client = FakeClient(["not json", "still not json"])
    ex = EntityExtractor(client).extract(CHUNK)
    assert client.calls == 2
    assert ex.entities == [] and ex.relations == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_extractor.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Write `insightgraph/ingestion/extractor.py`**

```python
import json
from insightgraph import config
from insightgraph.models import Chunk, Entity, Relation, Extraction

SYSTEM = (
    "You extract a knowledge graph from text. Return ONLY JSON with keys "
    '"entities" and "relations". Each entity has "name" and "type" where type '
    "is one of person, company, concept. Each relation has source, relation, "
    "target using entity names. Extract nothing that is not stated in the text."
)

class EntityExtractor:
    def __init__(self, client):
        self.client = client

    def extract(self, chunk: Chunk) -> Extraction:
        prompt = f"Text:\n{chunk.text}"
        raw = self.client.generate(prompt, system=SYSTEM, format_json=True)
        data = self._parse(raw)
        if data is None:
            raw = self.client.generate(
                prompt + "\n\nReturn STRICT valid JSON only, no prose.",
                system=SYSTEM, format_json=True,
            )
            data = self._parse(raw)
        if data is None:
            return Extraction()
        return self._build(data, chunk.chunk_id)

    def _parse(self, raw: str):
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, TypeError):
            pass
        return None

    def _build(self, data: dict, chunk_id: str) -> Extraction:
        entities = []
        for e in data.get("entities", []):
            name, etype = e.get("name"), e.get("type")
            if name and etype in config.ENTITY_TYPES:
                entities.append(Entity(name=name.strip(), type=etype, chunk_ids=[chunk_id]))
        relations = []
        for r in data.get("relations", []):
            if r.get("source") and r.get("relation") and r.get("target"):
                relations.append(Relation(
                    source=r["source"].strip(), relation=r["relation"].strip(),
                    target=r["target"].strip(), chunk_id=chunk_id,
                ))
        return Extraction(entities=entities, relations=relations)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_extractor.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add insightgraph/ingestion/extractor.py tests/test_extractor.py
git commit -m "feat: LLM EntityExtractor with JSON validation and retry"
```

---

## Task 6: EntityResolver

**Files:**
- Create: `insightgraph/ingestion/resolver.py`
- Test: `tests/test_resolver.py`

**Interfaces:**
- Consumes: `Entity`, `Relation`, `config.RESOLVE_THRESHOLD`, `rapidfuzz`.
- Produces: `EntityResolver(threshold=config.RESOLVE_THRESHOLD).resolve(entities: list[Entity], relations: list[Relation]) -> tuple[list[Entity], list[Relation], dict[str, str]]` returning `(canonical_entities, remapped_relations, alias_map)`. Merges entities of the **same type** whose normalized names match within threshold; canonical name is the longest variant; merged entity's `chunk_ids` is the union. `alias_map` maps every original name → canonical name. Relations are rewritten to canonical names.

- [ ] **Step 1: Write the failing test**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_resolver.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Write `insightgraph/ingestion/resolver.py`**

```python
from rapidfuzz import fuzz
from insightgraph import config
from insightgraph.models import Entity, Relation

def _norm(name: str) -> str:
    return " ".join(name.lower().replace(".", "").replace(",", "").split())

class EntityResolver:
    def __init__(self, threshold: int = config.RESOLVE_THRESHOLD):
        self.threshold = threshold

    def resolve(self, entities: list[Entity], relations: list[Relation]):
        clusters: list[list[Entity]] = []
        for ent in entities:
            placed = False
            for cluster in clusters:
                head = cluster[0]
                if head.type == ent.type and \
                   fuzz.ratio(_norm(head.name), _norm(ent.name)) >= self.threshold:
                    cluster.append(ent)
                    placed = True
                    break
            if not placed:
                clusters.append([ent])

        canonical, alias = [], {}
        for cluster in clusters:
            canon_name = max((e.name for e in cluster), key=len)
            chunk_ids = sorted({cid for e in cluster for cid in e.chunk_ids})
            canonical.append(Entity(name=canon_name, type=cluster[0].type, chunk_ids=chunk_ids))
            for e in cluster:
                alias[e.name] = canon_name

        remapped = [
            Relation(
                source=alias.get(r.source, r.source),
                relation=r.relation,
                target=alias.get(r.target, r.target),
                chunk_id=r.chunk_id,
            )
            for r in relations
        ]
        return canonical, remapped, alias
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_resolver.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add insightgraph/ingestion/resolver.py tests/test_resolver.py
git commit -m "feat: fuzzy EntityResolver with relation remapping"
```

---

## Task 7: GraphStore (NetworkX wrapper)

**Files:**
- Create: `insightgraph/stores/__init__.py`, `insightgraph/stores/graph_store.py`
- Test: `tests/test_graph_store.py`

**Interfaces:**
- Consumes: `Entity`, `Relation`, `networkx`.
- Produces: `GraphStore` — the **only** module importing `networkx`. Methods:
  - `.add_entity(entity: Entity) -> None` (merges `chunk_ids` if node exists)
  - `.add_relation(rel: Relation) -> None`
  - `.get_entity(name: str) -> dict | None` (returns `{name, type, chunk_ids}`)
  - `.get_neighbors(name: str, hops: int = 1) -> list[dict]` (returns facts `{source, relation, target}`)
  - `.all_nodes() -> list[dict]`, `.all_edges() -> list[dict]`
  - `.node_names() -> list[str]`
  - `.save(path: str) -> None`, classmethod `.load(path: str) -> "GraphStore"`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_graph_store.py
from insightgraph.models import Entity, Relation
from insightgraph.stores.graph_store import GraphStore

def _seed():
    g = GraphStore()
    g.add_entity(Entity("Alice", "person", ["c1"]))
    g.add_entity(Entity("Acme", "company", ["c1"]))
    g.add_entity(Entity("Beta", "company", ["c2"]))
    g.add_relation(Relation("Alice", "works_at", "Acme", "c1"))
    g.add_relation(Relation("Acme", "acquired", "Beta", "c2"))
    return g

def test_neighbors_one_hop():
    g = _seed()
    facts = g.get_neighbors("Alice", hops=1)
    assert {"source": "Alice", "relation": "works_at", "target": "Acme"} in facts

def test_neighbors_two_hops():
    g = _seed()
    facts = g.get_neighbors("Alice", hops=2)
    targets = {f["target"] for f in facts}
    assert "Beta" in targets

def test_add_entity_merges_chunk_ids():
    g = GraphStore()
    g.add_entity(Entity("Acme", "company", ["c1"]))
    g.add_entity(Entity("Acme", "company", ["c2"]))
    assert set(g.get_entity("Acme")["chunk_ids"]) == {"c1", "c2"}

def test_save_load_roundtrip(tmp_path):
    g = _seed()
    p = str(tmp_path / "graph.pkl")
    g.save(p)
    g2 = GraphStore.load(p)
    assert g2.get_entity("Acme")["type"] == "company"
    assert len(g2.all_edges()) == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_graph_store.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Write `insightgraph/stores/__init__.py`** (empty file)

- [ ] **Step 4: Write `insightgraph/stores/graph_store.py`**

```python
import pickle
import networkx as nx
from insightgraph.models import Entity, Relation

class GraphStore:
    def __init__(self):
        self._g = nx.MultiDiGraph()

    def add_entity(self, entity: Entity) -> None:
        if self._g.has_node(entity.name):
            existing = self._g.nodes[entity.name]
            merged = sorted(set(existing.get("chunk_ids", [])) | set(entity.chunk_ids))
            existing["chunk_ids"] = merged
            existing.setdefault("type", entity.type)
        else:
            self._g.add_node(entity.name, type=entity.type, chunk_ids=list(entity.chunk_ids))

    def add_relation(self, rel: Relation) -> None:
        for n in (rel.source, rel.target):
            if not self._g.has_node(n):
                self._g.add_node(n, type="concept", chunk_ids=[])
        self._g.add_edge(rel.source, rel.target, relation=rel.relation, chunk_id=rel.chunk_id)

    def get_entity(self, name: str) -> dict | None:
        if not self._g.has_node(name):
            return None
        d = self._g.nodes[name]
        return {"name": name, "type": d.get("type"), "chunk_ids": d.get("chunk_ids", [])}

    def get_neighbors(self, name: str, hops: int = 1) -> list[dict]:
        if not self._g.has_node(name):
            return []
        facts, frontier, seen = [], {name}, {name}
        for _ in range(hops):
            nxt = set()
            for node in frontier:
                for _, tgt, data in self._g.out_edges(node, data=True):
                    facts.append({"source": node, "relation": data["relation"], "target": tgt})
                    if tgt not in seen:
                        seen.add(tgt); nxt.add(tgt)
                for src, _, data in self._g.in_edges(node, data=True):
                    facts.append({"source": src, "relation": data["relation"], "target": node})
                    if src not in seen:
                        seen.add(src); nxt.add(src)
            frontier = nxt
        # dedupe preserving order
        out = []
        for f in facts:
            if f not in out:
                out.append(f)
        return out

    def all_nodes(self) -> list[dict]:
        return [{"name": n, "type": d.get("type"),
                 "degree": self._g.degree(n)} for n, d in self._g.nodes(data=True)]

    def all_edges(self) -> list[dict]:
        return [{"source": s, "relation": d["relation"], "target": t}
                for s, t, d in self._g.edges(data=True)]

    def node_names(self) -> list[str]:
        return list(self._g.nodes)

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self._g, f)

    @classmethod
    def load(cls, path: str) -> "GraphStore":
        store = cls()
        with open(path, "rb") as f:
            store._g = pickle.load(f)
        return store
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_graph_store.py -v`
Expected: PASS (4 tests).

- [ ] **Step 6: Commit**

```bash
git add insightgraph/stores/__init__.py insightgraph/stores/graph_store.py tests/test_graph_store.py
git commit -m "feat: GraphStore NetworkX wrapper with multi-hop neighbors"
```

---

## Task 8: VectorStore (ChromaDB wrapper)

**Files:**
- Create: `insightgraph/stores/vector_store.py`
- Test: `tests/test_vector_store.py`

**Interfaces:**
- Consumes: `Chunk`, `OllamaClient` (for embeddings), `chromadb`, `config.DATA_DIR`, `config.TOP_K`.
- Produces: `VectorStore(client, persist_dir)` with:
  - `.add_chunks(chunks: list[Chunk]) -> None` (embeds via `client.embed`, stores text + `doc_id` metadata under `chunk_id`)
  - `.query(text: str, k: int = config.TOP_K) -> list[dict]` returning `[{chunk_id, doc_id, text}]`
  - Uses a Chroma persistent client so data survives restarts.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_vector_store.py
from insightgraph.models import Chunk
from insightgraph.stores.vector_store import VectorStore

class FakeClient:
    # deterministic 2-D embedding: [len, count of 'a']
    def embed(self, text):
        return [float(len(text)), float(text.lower().count("a"))]

def test_add_and_query_returns_nearest(tmp_path):
    vs = VectorStore(FakeClient(), persist_dir=str(tmp_path))
    vs.add_chunks([
        Chunk("d1-0", "d1", "aaaa", 0),
        Chunk("d1-1", "d1", "zzzzzzzzzzzzzzzz", 1),
    ])
    results = vs.query("aaaa", k=1)
    assert results[0]["chunk_id"] == "d1-0"
    assert results[0]["doc_id"] == "d1"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_vector_store.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Write `insightgraph/stores/vector_store.py`**

```python
import chromadb
from insightgraph import config
from insightgraph.models import Chunk

class VectorStore:
    def __init__(self, client, persist_dir: str = config.DATA_DIR, collection: str = "chunks"):
        self.client = client
        self._chroma = chromadb.PersistentClient(path=persist_dir)
        self._col = self._chroma.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        self._col.add(
            ids=[c.chunk_id for c in chunks],
            embeddings=[self.client.embed(c.text) for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[{"doc_id": c.doc_id} for c in chunks],
        )

    def query(self, text: str, k: int = config.TOP_K) -> list[dict]:
        res = self._col.query(query_embeddings=[self.client.embed(text)], n_results=k)
        out = []
        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        for cid, doc, meta in zip(ids, docs, metas):
            out.append({"chunk_id": cid, "doc_id": meta.get("doc_id"), "text": doc})
        return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_vector_store.py -v`
Expected: PASS (1 test).

- [ ] **Step 5: Commit**

```bash
git add insightgraph/stores/vector_store.py tests/test_vector_store.py
git commit -m "feat: VectorStore ChromaDB wrapper with Ollama embeddings"
```

---

## Task 9: IngestionPipeline

**Files:**
- Create: `insightgraph/ingestion/pipeline.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `DocumentLoader`, `Chunker`, `EntityExtractor`, `EntityResolver`, `GraphStore`, `VectorStore`.
- Produces: `IngestionPipeline(loader, chunker, extractor, resolver, graph_store, vector_store).run(dir_path: str) -> IngestReport` where `IngestReport(dataclass)` has `docs_loaded: int`, `docs_failed: list[str]`, `chunks: int`, `entities: int`, `relations: int`. Orchestrates: load → chunk → extract per chunk → resolve all → populate graph → add chunks to vector store. Progress reported via optional `on_progress: Callable[[str], None]`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_pipeline.py
from insightgraph.models import Chunk, Entity, Relation, Extraction
from insightgraph.ingestion.pipeline import IngestionPipeline
from insightgraph.ingestion.resolver import EntityResolver
from insightgraph.stores.graph_store import GraphStore

class FakeLoader:
    def load_dir(self, path):
        from insightgraph.models import Document
        return [Document("d1", "d1.txt", "Alice works at Acme")], ["bad.pdf"]

class FakeChunker:
    def chunk(self, doc):
        return [Chunk("d1-0", "d1", "Alice works at Acme", 0)]

class FakeExtractor:
    def extract(self, chunk):
        return Extraction(
            entities=[Entity("Alice", "person", ["d1-0"]), Entity("Acme", "company", ["d1-0"])],
            relations=[Relation("Alice", "works_at", "Acme", "d1-0")],
        )

class FakeVectorStore:
    def __init__(self): self.added = []
    def add_chunks(self, chunks): self.added.extend(chunks)

def test_pipeline_populates_stores_and_reports():
    gs = GraphStore()
    vs = FakeVectorStore()
    pipe = IngestionPipeline(FakeLoader(), FakeChunker(), FakeExtractor(),
                             EntityResolver(), gs, vs)
    report = pipe.run("/whatever")
    assert report.docs_loaded == 1
    assert report.docs_failed == ["bad.pdf"]
    assert report.entities == 2
    assert report.relations == 1
    assert gs.get_entity("Acme")["type"] == "company"
    assert len(vs.added) == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_pipeline.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Write `insightgraph/ingestion/pipeline.py`**

```python
from dataclasses import dataclass, field
from typing import Callable

@dataclass
class IngestReport:
    docs_loaded: int = 0
    docs_failed: list = field(default_factory=list)
    chunks: int = 0
    entities: int = 0
    relations: int = 0

class IngestionPipeline:
    def __init__(self, loader, chunker, extractor, resolver, graph_store, vector_store):
        self.loader = loader
        self.chunker = chunker
        self.extractor = extractor
        self.resolver = resolver
        self.graph_store = graph_store
        self.vector_store = vector_store

    def run(self, dir_path: str, on_progress: Callable[[str], None] = lambda m: None) -> IngestReport:
        docs, failed = self.loader.load_dir(dir_path)
        on_progress(f"Loaded {len(docs)} documents ({len(failed)} failed)")

        all_chunks, all_entities, all_relations = [], [], []
        for doc in docs:
            chunks = self.chunker.chunk(doc)
            all_chunks.extend(chunks)
            for chunk in chunks:
                ex = self.extractor.extract(chunk)
                all_entities.extend(ex.entities)
                all_relations.extend(ex.relations)
            on_progress(f"Extracted from {doc.filename}")

        entities, relations, _ = self.resolver.resolve(all_entities, all_relations)
        for e in entities:
            self.graph_store.add_entity(e)
        for r in relations:
            self.graph_store.add_relation(r)
        self.vector_store.add_chunks(all_chunks)
        on_progress("Graph and vector store built")

        return IngestReport(
            docs_loaded=len(docs), docs_failed=failed, chunks=len(all_chunks),
            entities=len(entities), relations=len(relations),
        )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_pipeline.py -v`
Expected: PASS (1 test).

- [ ] **Step 5: Commit**

```bash
git add insightgraph/ingestion/pipeline.py tests/test_pipeline.py
git commit -m "feat: IngestionPipeline orchestration with report"
```

---

## Task 10: Retriever (fused vector + graph)

**Files:**
- Create: `insightgraph/query/__init__.py`, `insightgraph/query/retriever.py`
- Test: `tests/test_retriever.py`

**Interfaces:**
- Consumes: `VectorStore`, `GraphStore`.
- Produces: `Retriever(vector_store, graph_store).retrieve(question: str, k=config.TOP_K, hops=1) -> dict` returning `{"text_chunks": list[dict], "graph_facts": list[dict], "linked_entities": list[str]}`. Entity linking: case-insensitive substring match of each graph node name against the question. Graph facts gathered from `get_neighbors` for each linked entity. If no entities link, `graph_facts=[]` (graceful vector-only fallback).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_retriever.py
from insightgraph.query.retriever import Retriever

class FakeVS:
    def query(self, text, k=5):
        return [{"chunk_id": "d1-0", "doc_id": "d1", "text": "Alice works at Acme"}]

class FakeGS:
    def node_names(self):
        return ["Alice", "Acme", "Globex"]
    def get_neighbors(self, name, hops=1):
        if name == "Acme":
            return [{"source": "Alice", "relation": "works_at", "target": "Acme"}]
        return []

def test_links_entities_and_fuses_graph_facts():
    r = Retriever(FakeVS(), FakeGS())
    out = r.retrieve("What does Acme do?")
    assert "Acme" in out["linked_entities"]
    assert out["graph_facts"] == [{"source": "Alice", "relation": "works_at", "target": "Acme"}]
    assert out["text_chunks"][0]["chunk_id"] == "d1-0"

def test_no_entity_match_falls_back_to_vector_only():
    r = Retriever(FakeVS(), FakeGS())
    out = r.retrieve("Tell me something unrelated")
    assert out["linked_entities"] == []
    assert out["graph_facts"] == []
    assert len(out["text_chunks"]) == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_retriever.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Write `insightgraph/query/__init__.py`** (empty file)

- [ ] **Step 4: Write `insightgraph/query/retriever.py`**

```python
from insightgraph import config

class Retriever:
    def __init__(self, vector_store, graph_store):
        self.vector_store = vector_store
        self.graph_store = graph_store

    def retrieve(self, question: str, k: int = config.TOP_K, hops: int = 1) -> dict:
        text_chunks = self.vector_store.query(question, k=k)
        q_lower = question.lower()
        linked = [n for n in self.graph_store.node_names() if n.lower() in q_lower]

        facts, seen = [], set()
        for name in linked:
            for f in self.graph_store.get_neighbors(name, hops=hops):
                key = (f["source"], f["relation"], f["target"])
                if key not in seen:
                    seen.add(key)
                    facts.append(f)
        return {"text_chunks": text_chunks, "graph_facts": facts, "linked_entities": linked}
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_retriever.py -v`
Expected: PASS (2 tests).

- [ ] **Step 6: Commit**

```bash
git add insightgraph/query/__init__.py insightgraph/query/retriever.py tests/test_retriever.py
git commit -m "feat: Retriever fusing vector chunks and graph facts"
```

---

## Task 11: PromptBuilder

**Files:**
- Create: `insightgraph/query/prompt_builder.py`
- Test: `tests/test_prompt_builder.py`

**Interfaces:**
- Consumes: retrieval bundle from `Retriever`.
- Produces: `PromptBuilder().build(question: str, retrieval: dict, history: list[dict]) -> tuple[str, str]` returning `(system, prompt)`. `history` is a list of `{"role": "user"|"assistant", "content": str}`. Prompt includes graph facts rendered as `"source relation target"` triples, numbered text chunks labeled with their `doc_id`, the history, and the question. System instructs: cite chunk doc_ids used, and answer "I don't know based on these documents." when context is insufficient.

- [ ] **Step 1: Write the failing test**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_prompt_builder.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Write `insightgraph/query/prompt_builder.py`**

```python
SYSTEM = (
    "You answer questions using ONLY the provided context (graph facts and "
    "document excerpts). Cite the document ids you used in square brackets, e.g. [d1]. "
    "If the context does not contain the answer, reply exactly: "
    "\"I don't know based on these documents.\""
)

class PromptBuilder:
    def build(self, question: str, retrieval: dict, history: list[dict]) -> tuple[str, str]:
        facts = "\n".join(
            f"- {f['source']} {f['relation']} {f['target']}"
            for f in retrieval.get("graph_facts", [])
        ) or "(none)"

        chunks = "\n".join(
            f"[{c['doc_id']}] (chunk {i+1}): {c['text']}"
            for i, c in enumerate(retrieval.get("text_chunks", []))
        ) or "(none)"

        convo = "\n".join(f"{h['role'].capitalize()}: {h['content']}" for h in history)
        convo_block = f"Conversation so far:\n{convo}\n\n" if convo else ""

        prompt = (
            f"{convo_block}"
            f"Graph facts:\n{facts}\n\n"
            f"Document excerpts:\n{chunks}\n\n"
            f"Question: {question}"
        )
        return SYSTEM, prompt
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_prompt_builder.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add insightgraph/query/prompt_builder.py tests/test_prompt_builder.py
git commit -m "feat: PromptBuilder fusing graph facts, chunks, and history"
```

---

## Task 12: ConversationManager (multi-turn rewrite)

**Files:**
- Create: `insightgraph/query/conversation.py`
- Test: `tests/test_conversation.py`

**Interfaces:**
- Consumes: `OllamaClient`.
- Produces: `ConversationManager(client)` with:
  - `.history: list[dict]` (`{"role", "content"}`)
  - `.rewrite(question: str) -> str` — if history is empty, returns the question unchanged (no LLM call); otherwise asks the LLM to rewrite the follow-up into a standalone question using history.
  - `.record(role: str, content: str) -> None`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_conversation.py
from insightgraph.query.conversation import ConversationManager

class FakeClient:
    def __init__(self, response="What is Alice's role at Acme?"):
        self.response = response
        self.called = 0
    def generate(self, prompt, system="", format_json=False):
        self.called += 1
        return self.response

def test_first_question_not_rewritten():
    client = FakeClient()
    cm = ConversationManager(client)
    assert cm.rewrite("Who is Alice?") == "Who is Alice?"
    assert client.called == 0

def test_followup_is_rewritten_with_history():
    client = FakeClient("What is Alice's role at Acme?")
    cm = ConversationManager(client)
    cm.record("user", "Who is Alice?")
    cm.record("assistant", "Alice works at Acme.")
    out = cm.rewrite("What about her role there?")
    assert client.called == 1
    assert out == "What is Alice's role at Acme?"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_conversation.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Write `insightgraph/query/conversation.py`**

```python
REWRITE_SYSTEM = (
    "Rewrite the user's follow-up question into a standalone question that "
    "makes sense without the conversation. Resolve pronouns using the history. "
    "Return ONLY the rewritten question, nothing else."
)

class ConversationManager:
    def __init__(self, client):
        self.client = client
        self.history: list[dict] = []

    def record(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})

    def rewrite(self, question: str) -> str:
        if not self.history:
            return question
        convo = "\n".join(f"{h['role']}: {h['content']}" for h in self.history)
        prompt = f"History:\n{convo}\n\nFollow-up: {question}\n\nStandalone question:"
        return self.client.generate(prompt, system=REWRITE_SYSTEM).strip()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_conversation.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add insightgraph/query/conversation.py tests/test_conversation.py
git commit -m "feat: ConversationManager with follow-up rewriting"
```

---

## Task 13: Answerer (per-turn orchestration)

**Files:**
- Create: `insightgraph/query/answerer.py`
- Test: `tests/test_answerer.py`

**Interfaces:**
- Consumes: `OllamaClient`, `Retriever`, `PromptBuilder`, `ConversationManager`.
- Produces: `Answerer(client, retriever, prompt_builder, conversation).ask(question: str) -> dict` returning `{"answer": str, "citations": list[str], "graph_facts": list[dict], "linked_entities": list[str]}`. Flow: rewrite → retrieve → build prompt → generate → record both turns in conversation. Citations = unique `doc_id`s of retrieved chunks.

- [ ] **Step 1: Write the failing test**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_answerer.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Write `insightgraph/query/answerer.py`**

```python
class Answerer:
    def __init__(self, client, retriever, prompt_builder, conversation):
        self.client = client
        self.retriever = retriever
        self.prompt_builder = prompt_builder
        self.conversation = conversation

    def ask(self, question: str) -> dict:
        standalone = self.conversation.rewrite(question)
        retrieval = self.retriever.retrieve(standalone)
        system, prompt = self.prompt_builder.build(
            standalone, retrieval, self.conversation.history
        )
        answer = self.client.generate(prompt, system=system)

        self.conversation.record("user", question)
        self.conversation.record("assistant", answer)

        citations = sorted({c["doc_id"] for c in retrieval["text_chunks"]})
        return {
            "answer": answer,
            "citations": citations,
            "graph_facts": retrieval["graph_facts"],
            "linked_entities": retrieval["linked_entities"],
        }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_answerer.py -v`
Expected: PASS (1 test).

- [ ] **Step 5: Commit**

```bash
git add insightgraph/query/answerer.py tests/test_answerer.py
git commit -m "feat: Answerer orchestrating a full chat turn"
```

---

## Task 14: Graph visualization helper

**Files:**
- Create: `insightgraph/ui/__init__.py`, `insightgraph/ui/graph_view.py`
- Test: `tests/test_graph_view.py`

**Interfaces:**
- Consumes: `GraphStore`, `pyvis`.
- Produces: `build_graph_html(graph_store, height="600px") -> str` — returns an HTML string of the pyvis network. Node color by type (`person`=blue, `company`=green, `concept`=orange), node size scales with degree, edge labels are relation names. Pure function (no Streamlit dependency) so it is unit-testable.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_graph_view.py
from insightgraph.models import Entity, Relation
from insightgraph.stores.graph_store import GraphStore
from insightgraph.ui.graph_view import build_graph_html

def test_build_html_contains_nodes():
    g = GraphStore()
    g.add_entity(Entity("Alice", "person", ["c1"]))
    g.add_entity(Entity("Acme", "company", ["c1"]))
    g.add_relation(Relation("Alice", "works_at", "Acme", "c1"))
    html = build_graph_html(g)
    assert "Alice" in html
    assert "Acme" in html
    assert "works_at" in html
    assert "<html" in html.lower() or "<div" in html.lower()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_graph_view.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Write `insightgraph/ui/__init__.py`** (empty file)

- [ ] **Step 4: Write `insightgraph/ui/graph_view.py`**

```python
from pyvis.network import Network

COLORS = {"person": "#4a90d9", "company": "#5cb85c", "concept": "#f0ad4e"}

def build_graph_html(graph_store, height: str = "600px") -> str:
    net = Network(height=height, width="100%", directed=True, notebook=False)
    for node in graph_store.all_nodes():
        net.add_node(
            node["name"],
            label=node["name"],
            color=COLORS.get(node["type"], "#999999"),
            size=10 + 3 * node["degree"],
            title=f"{node['type']} (degree {node['degree']})",
        )
    for edge in graph_store.all_edges():
        net.add_edge(edge["source"], edge["target"], label=edge["relation"])
    return net.generate_html()
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_graph_view.py -v`
Expected: PASS (1 test).

- [ ] **Step 6: Commit**

```bash
git add insightgraph/ui/__init__.py insightgraph/ui/graph_view.py tests/test_graph_view.py
git commit -m "feat: pyvis graph visualization helper"
```

---

## Task 15: Streamlit app (manual wiring + persistence)

**Files:**
- Create: `insightgraph/ui/app.py`
- Test: manual (Streamlit UIs are validated by running, not unit tests).

**Interfaces:**
- Consumes: all components above.
- Produces: a runnable `streamlit run insightgraph/ui/app.py`. Responsibilities: run Ollama health check at startup (show actionable error if it fails); sidebar to point at a corpus folder and run ingestion with a progress log; persist graph (`GraphStore.save`) and load on restart; render graph HTML (left) + chat (right); each answer shows citations. Uses `st.session_state` to hold stores and the `ConversationManager`.

- [ ] **Step 1: Write `insightgraph/ui/app.py`**

```python
import os
import streamlit as st
import streamlit.components.v1 as components

from insightgraph import config
from insightgraph.llm.client import OllamaClient, OllamaUnavailable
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
from insightgraph.ui.graph_view import build_graph_html

GRAPH_PATH = os.path.join(config.DATA_DIR, "graph.pkl")

st.set_page_config(page_title="InsightGraph", layout="wide")

def get_client():
    client = OllamaClient()
    try:
        client.health_check()
    except OllamaUnavailable as e:
        st.error(str(e))
        st.stop()
    return client

def init_state():
    if "client" not in st.session_state:
        st.session_state.client = get_client()
    if "graph_store" not in st.session_state:
        os.makedirs(config.DATA_DIR, exist_ok=True)
        st.session_state.graph_store = (
            GraphStore.load(GRAPH_PATH) if os.path.exists(GRAPH_PATH) else GraphStore()
        )
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = VectorStore(st.session_state.client)
    if "conversation" not in st.session_state:
        st.session_state.conversation = ConversationManager(st.session_state.client)
    if "messages" not in st.session_state:
        st.session_state.messages = []

def run_ingestion(folder: str):
    client = st.session_state.client
    pipe = IngestionPipeline(
        DocumentLoader(), Chunker(), EntityExtractor(client),
        EntityResolver(), st.session_state.graph_store, st.session_state.vector_store,
    )
    log = st.empty()
    report = pipe.run(folder, on_progress=lambda m: log.write(m))
    st.session_state.graph_store.save(GRAPH_PATH)
    st.success(
        f"Ingested {report.docs_loaded} docs, {report.entities} entities, "
        f"{report.relations} relations. Failed: {report.docs_failed or 'none'}"
    )

init_state()
st.title("InsightGraph")

with st.sidebar:
    st.header("Corpus")
    folder = st.text_input("Documents folder", value="./corpus")
    if st.button("Ingest"):
        if os.path.isdir(folder):
            run_ingestion(folder)
        else:
            st.error(f"Not a folder: {folder}")

left, right = st.columns([1, 1])

with left:
    st.subheader("Knowledge Graph")
    if st.session_state.graph_store.node_names():
        components.html(build_graph_html(st.session_state.graph_store), height=620)
    else:
        st.info("Ingest a corpus to build the graph.")

with right:
    st.subheader("Chat")
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("citations"):
                st.caption("Sources: " + ", ".join(msg["citations"]))

    if question := st.chat_input("Ask about your documents"):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)
        answerer = Answerer(
            st.session_state.client,
            Retriever(st.session_state.vector_store, st.session_state.graph_store),
            PromptBuilder(), st.session_state.conversation,
        )
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = answerer.ask(question)
            st.write(result["answer"])
            if result["citations"]:
                st.caption("Sources: " + ", ".join(result["citations"]))
        st.session_state.messages.append({
            "role": "assistant", "content": result["answer"],
            "citations": result["citations"],
        })
```

- [ ] **Step 2: Verify it imports without error**

Run: `python -c "import ast; ast.parse(open('insightgraph/ui/app.py').read())"`
Expected: no output (valid syntax).

- [ ] **Step 3: Manual smoke test**

Ensure Ollama is running and models are pulled. Create `./corpus` with 2–3 small `.txt` files. Run: `streamlit run insightgraph/ui/app.py`. Ingest, confirm the graph renders, ask a question, confirm an answer with citations appears.

- [ ] **Step 4: Commit**

```bash
git add insightgraph/ui/app.py
git commit -m "feat: Streamlit app wiring ingestion, graph view, and chat"
```

---

## Task 16: Evaluation set (gold Q&A)

**Files:**
- Create: `tests/eval/__init__.py`, `tests/eval/gold_qa.py`, `corpus/` (sample docs)
- Test: `tests/eval/gold_qa.py` is a runnable script, not a pytest test (needs live Ollama).

**Interfaces:**
- Consumes: full stack + a live Ollama.
- Produces: `tests/eval/gold_qa.py` that ingests `corpus/`, runs ~8–10 questions (including 2–3 relationship/multi-hop questions), prints each answer + whether an expected keyword appears, and a final score. This is the evidence artifact for the write-up.

- [ ] **Step 1: Create a small curated corpus**

Create `corpus/acme.txt`, `corpus/people.txt`, `corpus/projects.txt` with a few paragraphs describing people, the companies they work at, acquisitions, and projects/concepts (e.g. GDPR). Ensure at least one fact spans two documents (a multi-hop path).

- [ ] **Step 2: Write `tests/eval/__init__.py`** (empty file)

- [ ] **Step 3: Write `tests/eval/gold_qa.py`**

```python
"""Run: python tests/eval/gold_qa.py  (requires a live Ollama)."""
import shutil
from insightgraph import config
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
    {"q": "Where does Alice work?", "expect": "Acme"},
    {"q": "What company did Acme acquire?", "expect": "Beta"},
    # add 6-8 more, including 2-3 relationship/multi-hop questions
]

def main():
    client = OllamaClient()
    client.health_check()
    gs, vs = GraphStore(), VectorStore(client, persist_dir="./data_eval")
    shutil.rmtree("./data_eval", ignore_errors=True)
    pipe = IngestionPipeline(DocumentLoader(), Chunker(), EntityExtractor(client),
                             EntityResolver(), gs, vs)
    report = pipe.run("corpus", on_progress=print)
    print(f"\nIngest: {report}\n")

    passed = 0
    for item in GOLD:
        cm = ConversationManager(client)  # fresh context per question
        answerer = Answerer(client, Retriever(vs, gs), PromptBuilder(), cm)
        out = answerer.ask(item["q"])
        ok = item["expect"].lower() in out["answer"].lower()
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {item['q']}")
        print(f"    -> {out['answer']}  (sources: {out['citations']})")
    print(f"\nScore: {passed}/{len(GOLD)}")

if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the evaluation**

Run: `python tests/eval/gold_qa.py`
Expected: ingest report, then PASS/FAIL per question and a final score. Iterate on prompts/corpus until relationship questions pass.

- [ ] **Step 5: Commit**

```bash
git add tests/eval corpus
git commit -m "test: gold Q&A evaluation set and sample corpus"
```

---

## Task 17: Full test-suite gate + README polish

**Files:**
- Modify: `README.md`

**Interfaces:** none.

- [ ] **Step 1: Run the whole unit suite**

Run: `pytest -v`
Expected: all unit tests pass (Tasks 1–14). Eval script excluded (it's not collected by pytest since it has no `test_` functions).

- [ ] **Step 2: Update `README.md`**

Add a "How it works" section summarizing the two pipelines, an "Architecture" diagram reference to the spec, and a "Running the evaluation" line (`python tests/eval/gold_qa.py`).

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: README architecture and usage"
```

---

## Self-Review

**Spec coverage check:**
- §2 stack → Tasks 0 (deps), 2 (Ollama), 7 (NetworkX), 8 (Chroma), 14 (pyvis), 15 (Streamlit). ✅
- §4.1 ingestion (Loader/Chunker/Extractor/Resolver/Builder) → Tasks 3, 4, 5, 6, 9. ✅
- §4.2 query (GraphStore/Retriever/PromptBuilder/ConversationManager/Answerer) → Tasks 7, 10, 11, 12, 13. ✅
- §4.3 UI → Tasks 14, 15. ✅
- §5 error handling: malformed JSON (Task 5), corrupt file (Task 3), Ollama down (Tasks 2 + 15), no entity link fallback (Task 10), "I don't know" (Task 11). ✅
- §6 testing: unit (Tasks 1–14), component-with-LLM (extractor/conversation tests use fakes; live behavior exercised in Task 16), eval set (Task 16), manual demo (Task 15 Step 3). ✅
- Traceability constraint (chunk_ids everywhere) → Tasks 5, 6, 7, 8. ✅
- "GraphStore sole networkx importer" → Task 7 only. ✅

**Placeholder scan:** No TBDs; every code step has complete code. Task 16 corpus content is described with concrete required properties (multi-hop fact) rather than left blank — acceptable as it's author-authored sample data, and the gold set has a "add 6-8 more" note which is intentional author work, flagged explicitly.

**Type consistency:** `Extraction`, `Entity`, `Relation`, `Chunk`, `Document` signatures consistent across Tasks 1→16. `retrieve()` return dict keys (`text_chunks`, `graph_facts`, `linked_entities`) consistent between Tasks 10, 11, 13. `ask()` return keys consistent between Tasks 13 and 15/16. `build()` returns `(system, prompt)` consistently in Tasks 11, 13. ✅

One flagged residual: Task 16's gold set is intentionally a starting stub (2 seeded + author adds more) — this is deliberate author work for their own corpus, not a plan gap.
