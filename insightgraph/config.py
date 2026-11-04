OLLAMA_URL = "http://localhost:11434"
LLM_MODEL = "llama3.1:8b"
EMBED_MODEL = "nomic-embed-text"

CHUNK_SIZE = 700          # approx tokens per chunk
CHUNK_OVERLAP = 100
RESOLVE_THRESHOLD = 88    # rapidfuzz score (0-100) to merge entities
TOP_K = 5                 # vector results per query
GRAPH_HOPS = 2            # neighbor hops pulled per linked entity (multi-hop RAG)

DATA_DIR = "./data"       # persisted graph + chroma live here
ENTITY_TYPES = ("person", "company", "concept")
