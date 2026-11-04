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
        # Skip an identical existing edge so re-ingesting the same corpus does not
        # accumulate duplicate parallel edges (inflating degree and the graph view).
        if self._g.has_edge(rel.source, rel.target):
            for data in self._g.get_edge_data(rel.source, rel.target).values():
                if data.get("relation") == rel.relation and data.get("chunk_id") == rel.chunk_id:
                    return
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
                    facts.append({"source": node, "relation": data["relation"],
                                  "target": tgt, "chunk_id": data.get("chunk_id")})
                    if tgt not in seen:
                        seen.add(tgt); nxt.add(tgt)
                for src, _, data in self._g.in_edges(node, data=True):
                    facts.append({"source": src, "relation": data["relation"],
                                  "target": node, "chunk_id": data.get("chunk_id")})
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
