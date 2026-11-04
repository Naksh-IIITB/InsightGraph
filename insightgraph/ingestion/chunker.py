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
