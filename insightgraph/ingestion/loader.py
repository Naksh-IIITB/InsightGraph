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
