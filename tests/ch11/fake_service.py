"""The Chapter 10 stand-in, which also knows the service's health query."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "ch10"))

import fake_costs  # noqa: E402
from meridian import graph as database  # noqa: E402
from meridian import service  # noqa: E402

PASSAGES = 83


def install(monkeypatch):
    fake = fake_costs.install(monkeypatch)
    trip = database.trip

    def health_aware(query, parameters):
        if query.startswith("MATCH (c:Chunk) WHERE c.embedding IS NOT NULL"):
            return [{"n": PASSAGES}]
        return trip(query, parameters)

    monkeypatch.setattr(database, "trip", health_aware)
    return fake
