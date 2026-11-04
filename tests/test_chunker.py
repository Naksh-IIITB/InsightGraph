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
