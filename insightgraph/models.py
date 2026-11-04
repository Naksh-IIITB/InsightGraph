from dataclasses import dataclass, field

@dataclass
class Document:
    doc_id: str
    filename: str
    raw_text: str

@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    position: int

@dataclass
class Entity:
    name: str
    type: str
    chunk_ids: list[str] = field(default_factory=list)

@dataclass
class Relation:
    source: str
    relation: str
    target: str
    chunk_id: str

@dataclass
class Extraction:
    entities: list[Entity] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
