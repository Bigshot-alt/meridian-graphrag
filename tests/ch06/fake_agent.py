"""The Chapter 5 stand-in, taught the one new query of Chapter 6."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "ch05"))
sys.path.insert(0, str(Path(__file__).parents[1] / "ch04"))

import fake_evidence  # noqa: E402
from meridian import memory, tools  # noqa: E402


class FakeAgentGraph(fake_evidence.FakeEvidence):
    def fetch(self, query: str, **params) -> list[dict]:
        if query == tools.DOCUMENT:
            return self.document(**params)
        return super().fetch(query, **params)

    def document(self, document, allowed) -> list[dict]:
        rows = [
            {"id": c["chunk_id"], "text": c["text"],
             "classification": c["classification"]}
            for c in self.nodes["Chunk"]
            if c["document_id"] == document and c["classification"] in allowed
        ]
        return sorted(rows, key=lambda row: row["id"])


def install(monkeypatch) -> FakeAgentGraph:
    graph = FakeAgentGraph()
    fake_evidence.install(monkeypatch)
    for module in (fake_evidence.retrieval, fake_evidence.evidence, tools,
                   memory):
        monkeypatch.setattr(module, "fetch", graph.fetch)
    return graph
