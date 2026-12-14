"""Fixtures shared by the Chapter 4 tests."""
import pytest

import fake_graph


@pytest.fixture
def fake(monkeypatch):
    """Replace the database with the stand-in for one test."""
    return fake_graph.install(monkeypatch)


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
