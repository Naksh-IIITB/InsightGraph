import chromadb
from insightgraph import config
from insightgraph.models import Chunk

class VectorStore:
    def __init__(self, client, persist_dir: str = config.DATA_DIR, collection: str = "chunks"):
        self.client = client
        self._collection = collection
        self._chroma = chromadb.PersistentClient(path=persist_dir)
        self._col = self._chroma.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )

    def reset(self) -> None:
        # Drop and recreate the collection so a re-ingestion starts clean rather
        # than mixing a new corpus into the old one.
        self._chroma.delete_collection(self._collection)
        self._col = self._chroma.get_or_create_collection(
            name=self._collection, metadata={"hnsw:space": "cosine"}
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
