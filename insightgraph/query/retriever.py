import re
from insightgraph import config

# Generic tokens that must not, on their own, link a node to a question — org
# suffixes plus a few common function words. Keeps "Acme Corporation" from
# linking on "corporation" while still linking on the distinctive token "acme".
_STOP = {
    "corp", "corporation", "inc", "incorporated", "ltd", "limited", "llc", "co",
    "company", "companies", "systems", "system", "group", "framework",
    "the", "and", "of", "a", "an", "for", "was", "are", "who", "what", "how",
}


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class Retriever:
    def __init__(self, vector_store, graph_store):
        self.vector_store = vector_store
        self.graph_store = graph_store

    def retrieve(self, question: str, k: int = config.TOP_K,
                 hops: int = config.GRAPH_HOPS) -> dict:
        text_chunks = self.vector_store.query(question, k=k)

        # Entity linking: match on whole-word tokens, not raw substring. Canonical
        # node names are the *longest* variant (e.g. "Acme Corporation"), so a
        # question that says just "Acme" must still link. A node links if the
        # full normalized name appears as a phrase, or a distinctive token of the
        # name (len >= 3, not a generic stop word) appears as a whole word.
        q_tokens = set(_tokens(question))
        q_norm = " ".join(_tokens(question))
        linked = []
        for name in self.graph_store.node_names():
            name_tokens = _tokens(name)
            if not name_tokens:
                continue
            name_norm = " ".join(name_tokens)
            phrase_hit = re.search(rf"\b{re.escape(name_norm)}\b", q_norm) is not None
            token_hit = any(
                t in q_tokens and len(t) >= 3 and t not in _STOP for t in name_tokens
            )
            if phrase_hit or token_hit:
                linked.append(name)

        facts, seen = [], set()
        for name in linked:
            for f in self.graph_store.get_neighbors(name, hops=hops):
                key = (f["source"], f["relation"], f["target"])
                if key not in seen:
                    seen.add(key)
                    facts.append(f)
        return {"text_chunks": text_chunks, "graph_facts": facts, "linked_entities": linked}
