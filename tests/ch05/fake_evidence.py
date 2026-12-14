"""The Chapter 4 stand-in, taught the two queries of evidence assembly.

Similarity scores come from recorded_similarity.json, which holds the score
Neo4j's vector.similarity.cosine() gives for every recorded question and
every passage. They were computed from the real vectors.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "ch04"))

import fake_graph  # noqa: E402
from meridian import evidence, retrieval, text_to_cypher  # noqa: E402

SIMILARITY = json.loads(
    (Path(__file__).parent / "recorded_similarity.json").read_text("utf-8"))
POSITION = {chunk: n for n, chunk in enumerate(SIMILARITY["chunks"])}


class FakeEvidence(fake_graph.FakeGraph):
    def fetch(self, query: str, **params) -> list[dict]:
        if query == evidence.CITED:
            return self.cited(**params)
        if query == evidence.STANDING:
            return self.standing(**params)
        return super().fetch(query, **params)

    def cited(self, documents, target, allowed, k) -> list[dict]:
        scores = SIMILARITY["scores"][fake_graph.BY_TEXT[target]]
        rows = [
            {"id": c["chunk_id"], "document_id": c["document_id"],
             "text": c["text"], "classification": c["classification"],
             "score": scores[POSITION[c["chunk_id"]]]}
            for c in self.nodes["Chunk"]
            if c["document_id"] in documents and c["classification"] in allowed
        ]
        return sorted(rows, key=lambda r: (-r["score"], r["id"]))[:k]

    def standing(self, documents, allowed) -> list[dict]:
        newer = {link["end"]: link["start"] for link in self.links["SUPERSEDES"]}
        return [
            {"id": d["document_id"], "title": d["title"], "type": d["type"],
             "status": d["status"], "published": str(d["published_at"]),
             "superseded_by": newer.get(d["document_id"])}
            for d in self.nodes["Document"]
            if d["document_id"] in documents and d["classification"] in allowed
        ]


def install(monkeypatch) -> FakeEvidence:
    graph = FakeEvidence()
    monkeypatch.setattr(retrieval, "fetch", graph.fetch)
    monkeypatch.setattr(retrieval, "embed", fake_graph.fake_embed)
    monkeypatch.setattr(evidence, "fetch", graph.fetch)
    monkeypatch.setattr(evidence, "embed", fake_graph.fake_embed)
    monkeypatch.setattr(text_to_cypher, "database_problems", graph.explain)
    monkeypatch.setattr(text_to_cypher, "run_read_only", graph.run)
    return graph
