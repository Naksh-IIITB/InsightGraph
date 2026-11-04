from dataclasses import dataclass, field
from typing import Callable

@dataclass
class IngestReport:
    docs_loaded: int = 0
    docs_failed: list = field(default_factory=list)
    chunks: int = 0
    chunks_failed: int = 0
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
        chunks_failed = 0
        for doc in docs:
            chunks = self.chunker.chunk(doc)
            all_chunks.extend(chunks)
            for chunk in chunks:
                # A transient Ollama error on one chunk must not kill the run
                # (spec §5: resilient ingestion). Skip it and keep going.
                try:
                    ex = self.extractor.extract(chunk)
                except Exception as err:
                    chunks_failed += 1
                    on_progress(f"  ! extraction failed for {chunk.chunk_id}: {err}")
                    continue
                all_entities.extend(ex.entities)
                all_relations.extend(ex.relations)
            on_progress(f"Extracted from {doc.filename}")

        entities, relations, _ = self.resolver.resolve(all_entities, all_relations)
        for e in entities:
            self.graph_store.add_entity(e)
        for r in relations:
            self.graph_store.add_relation(r)
        # Embedding also calls the LLM server; embed the chunks that succeed and
        # report the rest rather than aborting the whole ingestion.
        embedded = 0
        for chunk in all_chunks:
            try:
                self.vector_store.add_chunks([chunk])
                embedded += 1
            except Exception as err:
                chunks_failed += 1
                on_progress(f"  ! embedding failed for {chunk.chunk_id}: {err}")
        on_progress("Graph and vector store built")

        return IngestReport(
            docs_loaded=len(docs), docs_failed=failed, chunks=len(all_chunks),
            chunks_failed=chunks_failed,
            entities=len(entities), relations=len(relations),
        )
