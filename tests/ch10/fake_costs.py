"""The Chapter 9 stand-in, reached the way the real database is reached:
every module's fetch is graph.fetch again, and only graph.trip, the one
round trip to the database, is replaced."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "ch09"))

import fake_security  # noqa: E402
from meridian import costs  # noqa: E402
from meridian import graph as database  # noqa: E402


def install(monkeypatch):
    fake = fake_security.install(monkeypatch)
    monkeypatch.setattr(database, "trip",
                        lambda query, parameters: fake.fetch(query,
                                                             **parameters))
    for module in costs.READERS:
        monkeypatch.setattr(module, "fetch", database.fetch)
    return fake
