"""The Chapter 8 stand-in, plus search results for the Chapter 9 questions.

recorded_security.json was computed outside Neo4j with the same model
weights, like the Chapter 8 recordings. A live test compares it with the
real database.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "ch08"))

import fake_benchmark  # noqa: E402
from fake_benchmark import fake_evidence, fake_graph  # noqa: E402
from meridian import security  # noqa: E402

NEW = json.loads((HERE / "recorded_security.json").read_text(encoding="utf-8"))
assert NEW["chunks"] == fake_evidence.SIMILARITY["chunks"]
for qid, text in NEW["queries"].items():
    fake_graph.RECORDED["queries"][qid] = text
    fake_graph.RECORDED["vector"][qid] = NEW["vector"][qid]
    fake_graph.RECORDED["keyword"][qid] = NEW["keyword"][qid]
    fake_graph.BY_TEXT[text] = qid
    fake_graph.BY_WORDS[fake_graph.words(text)] = qid
    fake_evidence.SIMILARITY["scores"][qid] = NEW["scores"][qid]


def install(monkeypatch):
    graph = fake_benchmark.install(monkeypatch)
    monkeypatch.setattr(security, "fetch", graph.fetch)
    return graph
