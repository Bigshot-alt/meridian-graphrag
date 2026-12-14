"""Fixtures shared by the Chapter 7 tests."""
import sys
from pathlib import Path

import pytest

for chapter in ("ch06", "ch05", "ch04"):
    sys.path.insert(0, str(Path(__file__).parents[1] / chapter))

import fake_incident  # noqa: E402


@pytest.fixture
def fake(monkeypatch):
    """Replace the database and the embedding model for one test."""
    return fake_incident.install(monkeypatch)


@pytest.fixture
def platform(tmp_path):
    """A stand-in platform of its own, at the start of the outage."""
    from meridian.operations import Platform

    return Platform(tmp_path / "platform.json")


@pytest.fixture(scope="module")
def live():
    """Skip the test unless Neo4j is running with the embeddings loaded."""
    from meridian import graph

    try:
        with graph.connect() as driver:
            driver.verify_connectivity()
        loaded = graph.fetch(
            "MATCH (c:Chunk) WHERE c.embedding IS NOT NULL "
            "RETURN count(c) AS n")[0]["n"]
    except Exception as error:
        pytest.skip(f"Neo4j is not running: {type(error).__name__}")
    if loaded != 83:
        pytest.fail("Run python -m meridian.embeddings first.", pytrace=False)
