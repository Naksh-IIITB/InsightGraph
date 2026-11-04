SYSTEM = (
    "You answer questions using ONLY the provided context (graph facts and "
    "document excerpts). Cite the document ids you used in square brackets, e.g. [d1]. "
    "If the context does not contain the answer, reply exactly: "
    "\"I don't know based on these documents.\""
)

def _doc_id(chunk_id):
    # chunk_id is "<doc_id>-<position>"; recover the doc_id for citation.
    if isinstance(chunk_id, str) and "-" in chunk_id:
        return chunk_id.rsplit("-", 1)[0]
    return None


class PromptBuilder:
    def build(self, question: str, retrieval: dict, history: list[dict]) -> tuple[str, str]:
        fact_lines = []
        for f in retrieval.get("graph_facts", []):
            doc = _doc_id(f.get("chunk_id"))
            src = f" [{doc}]" if doc else ""
            fact_lines.append(f"- {f['source']} {f['relation']} {f['target']}{src}")
        facts = "\n".join(fact_lines) or "(none)"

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
