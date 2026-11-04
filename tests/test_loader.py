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
