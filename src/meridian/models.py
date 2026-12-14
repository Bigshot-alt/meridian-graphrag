from dataclasses import dataclass
from typing import Literal

Classification = Literal[
    "Public",
    "Internal",
    "Confidential",
    "Restricted",
]


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    document_id: str
    text: str
    classification: Classification
    chunk_index: int


@dataclass(frozen=True)
class GraphRecord:
    subject_id: str
    relationship: str
    object_id: str
    source_id: str
    evidence_chunk_ids: tuple[str, ...]


@dataclass(frozen=True)
class RetrievalResult:
    result_id: str
    kind: Literal["chunk", "graph_fact"]
    content: str
    evidence_ids: tuple[str, ...]
    classification: Classification
    score: float | None
