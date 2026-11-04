# EntityResolver merges near-duplicate entities using fuzzy matching.
# Known limitation: token_set_ratio will merge short names that are subsets
# of longer names (e.g., "Alice" and "Alice Johnson"), an accepted tradeoff.

from rapidfuzz import fuzz
from insightgraph import config
from insightgraph.models import Entity, Relation

def _norm(name: str) -> str:
    return " ".join(name.lower().replace(".", "").replace(",", "").split())

class EntityResolver:
    def __init__(self, threshold: int = config.RESOLVE_THRESHOLD):
        self.threshold = threshold

    def resolve(self, entities: list[Entity], relations: list[Relation]):
        clusters: list[list[Entity]] = []
        for ent in entities:
            placed = False
            for cluster in clusters:
                head = cluster[0]
                # token_set_ratio handles subset/reordered name variants generically
                if head.type == ent.type and \
                   fuzz.token_set_ratio(_norm(head.name), _norm(ent.name)) >= self.threshold:
                    cluster.append(ent)
                    placed = True
                    break
            if not placed:
                clusters.append([ent])

        canonical, alias = [], {}
        for cluster in clusters:
            canon_name = max((e.name for e in cluster), key=len)
            chunk_ids = sorted({cid for e in cluster for cid in e.chunk_ids})
            canonical.append(Entity(name=canon_name, type=cluster[0].type, chunk_ids=chunk_ids))
            for e in cluster:
                alias[e.name] = canon_name

        remapped = [
            Relation(
                source=alias.get(r.source, r.source),
                relation=r.relation,
                target=alias.get(r.target, r.target),
                chunk_id=r.chunk_id,
            )
            for r in relations
        ]
        return canonical, remapped, alias
