import json
from insightgraph import config
from insightgraph.models import Chunk, Entity, Relation, Extraction

SYSTEM = (
    "You extract a knowledge graph from text. Return ONLY JSON with keys "
    '"entities" and "relations". Each entity has "name" and "type" where type '
    "is one of person, company, concept. Each relation has source, relation, "
    "target using entity names. Extract nothing that is not stated in the text."
)

class EntityExtractor:
    def __init__(self, client):
        self.client = client

    def extract(self, chunk: Chunk) -> Extraction:
        prompt = f"Text:\n{chunk.text}"
        raw = self.client.generate(prompt, system=SYSTEM, format_json=True)
        data = self._parse(raw)
        if data is None:
            raw = self.client.generate(
                prompt + "\n\nReturn STRICT valid JSON only, no prose.",
                system=SYSTEM, format_json=True,
            )
            data = self._parse(raw)
        if data is None:
            return Extraction()
        return self._build(data, chunk.chunk_id)

    def _parse(self, raw: str):
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, TypeError):
            pass
        return None

    def _build(self, data: dict, chunk_id: str) -> Extraction:
        entities = []
        for e in data.get("entities", []) or []:
            if not isinstance(e, dict):
                continue
            name, etype = e.get("name"), e.get("type")
            # A live LLM occasionally emits non-string values (ints, nulls, objects);
            # skip anything that isn't a usable string rather than crash the run.
            if isinstance(name, str) and name.strip() and etype in config.ENTITY_TYPES:
                entities.append(Entity(name=name.strip(), type=etype, chunk_ids=[chunk_id]))
        relations = []
        for r in data.get("relations", []) or []:
            if not isinstance(r, dict):
                continue
            source, relation, target = r.get("source"), r.get("relation"), r.get("target")
            if all(isinstance(v, str) and v.strip() for v in (source, relation, target)):
                relations.append(Relation(
                    source=source.strip(), relation=relation.strip(),
                    target=target.strip(), chunk_id=chunk_id,
                ))
        return Extraction(entities=entities, relations=relations)
