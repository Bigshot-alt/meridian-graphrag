"""The Chapter 6 stand-in, also installed for the incident workflow."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "ch06"))

import fake_agent  # noqa: E402
from meridian import incident  # noqa: E402


def install(monkeypatch):
    graph = fake_agent.install(monkeypatch)
    monkeypatch.setattr(incident, "fetch", graph.fetch)
    return graph
