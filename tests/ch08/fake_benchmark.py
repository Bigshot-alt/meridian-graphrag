"""The Chapter 7 stand-in, plus search results for the held-out questions.

The Chapter 4 and 5 recordings came from Neo4j. recorded_new.json does not:
it was computed outside the database with the same model weights, and its
note says how. The live tests compare it with the real database.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
for chapter in ("ch07", "ch06", "ch05", "ch04"):
    sys.path.insert(0, str(HERE.parent / chapter))

import fake_evidence  # noqa: E402
import fake_graph  # noqa: E402
import fake_incident  # noqa: E402

NEW = json.loads((HERE / "recorded_new.json").read_text(encoding="utf-8"))
assert NEW["chunks"] == fake_evidence.SIMILARITY["chunks"]
for qid, text in NEW["queries"].items():
    fake_graph.RECORDED["queries"][qid] = text
    fake_graph.RECORDED["vector"][qid] = NEW["vector"][qid]
    fake_graph.RECORDED["keyword"][qid] = NEW["keyword"][qid]
    fake_graph.BY_TEXT[text] = qid
    fake_graph.BY_WORDS[fake_graph.words(text)] = qid
    fake_evidence.SIMILARITY["scores"][qid] = NEW["scores"][qid]


def install(monkeypatch):
    return fake_incident.install(monkeypatch)
