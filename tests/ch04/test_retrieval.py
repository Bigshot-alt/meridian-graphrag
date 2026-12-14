"""Checks for Chapter 4, Sections 4.1 to 4.3.

The first group runs anywhere. It uses fake_graph.py, which answers from the
loader's own rows and from search results recorded from a real database.
The second group needs Neo4j with embeddings loaded
(python -m meridian.embeddings) and checks that the database agrees.
The `fake` and `live` fixtures are in conftest.py.
"""
import json

import pytest

import fake_graph
from meridian import embeddings, evaluation, retrieval
from meridian.models import RetrievalResult

ROLE = "RL02"
EXPECTED = {
    "Vectors": [2, 0, 0, 2, 9, 5],
    "Keywords": [3, 0, 0, 1, 8, 5],
    "Passages": [3, 0, 0, 2, 9, 5],
    "Graph": [5, 7, 18, 6, 7, 6],
    "Hybrid": [6, 7, 18, 6, 12, 7],
}
RETRIEVERS = {
    "Vectors": retrieval.retrieve_vectors,
    "Keywords": retrieval.retrieve_keywords,
    "Passages": retrieval.retrieve_passages,
    "Graph": retrieval.retrieve_graph,
    "Hybrid": retrieval.retrieve_hybrid,
}
IN02 = "What was the primary service failure in incident IN02?"


def ids(results):
    return [result.result_id for result in results]


def documents(results):
    return {result.result_id[:3] for result in results}


# ---------- runs anywhere ----------

def result(name):
    return RetrievalResult(name, "chunk", name, (name[:3],), "Internal", 1.0)


def test_fusion_prefers_what_both_searches_found():
    first = [result("D01-C001"), result("D02-C001"), result("D03-C001")]
    second = [result("D09-C001"), result("D02-C001"), result("D03-C001")]
    fused = retrieval.fuse(first, second, k=3)
    assert ids(fused) == ["D02-C001", "D03-C001", "D01-C001"]
    assert fused[0].score == pytest.approx(2 / 62)
    assert fused[2].score == pytest.approx(1 / 61)


def test_scoreboard_matches_the_book(fake):
    for name, retrieve in RETRIEVERS.items():
        table = evaluation.run_evaluation(retrieve, ROLE)
        assert [row["needed"] for row in table.values()] == [7, 7, 18, 6, 13, 9]
        assert [row["found"] for row in table.values()] == EXPECTED[name], name
    returned = {name: sum(row["returned"] for row in
                          evaluation.run_evaluation(fn, ROLE).values())
                for name, fn in RETRIEVERS.items()}
    assert returned == {"Vectors": 120, "Keywords": 120, "Passages": 120,
                        "Graph": 201, "Hybrid": 321}


def test_an_identifier_is_found_by_keywords_and_missed_by_vectors(fake):
    assert "D19" not in documents(retrieval.retrieve_vectors(IN02, ROLE))
    assert ids(retrieval.retrieve_keywords(IN02, ROLE))[0] == "D19-C001"
    assert "D19" in documents(retrieval.retrieve_passages(IN02, ROLE))


def test_passages_above_the_role_are_never_returned(fake):
    question = "billing contacts for Harbor Finance"
    for retrieve in (retrieval.retrieve_vectors, retrieval.retrieve_keywords,
                     retrieval.retrieve_passages):
        found = retrieve(question, ROLE)
        assert found and {r.classification for r in found} == {"Internal"}
        assert not documents(found) & {"D12", "D24"}
        assert retrieve(question, "RL03") == []
    assert retrieval.about("D12", ROLE) == []


@pytest.mark.parametrize("question, expected, unclear", [
    ("Who owns the Inventory API?", ["S09"], []),
    ("What services does Dispatch depend on directly?", ["S08"], []),
    ("Is stock-api down?", ["S09"], []),
    ("Which customer has the Platinum SLA?", [], []),
    ("Which Inventory do you mean?", [], ["inventory"]),
    ("What is the exact financial compensation owed to C01 for IN01?",
     ["C01", "IN01"], []),
    ("Who is on call for Commerce Engineering on 2026-10-28?", ["T02"], []),
    ("Are Inventory API and Inventory Catalog the same service?",
     ["S10", "S09"], []),
])
def test_entities_are_linked_by_id_name_alias_or_one_clear_word(
        fake, question, expected, unclear):
    assert retrieval.link_entities(question) == (expected, unclear)


def test_a_path_keeps_its_order_and_its_evidence(fake):
    found = retrieval.retrieve_graph(
        "How is Admin Console connected to Inventory API?", ROLE)
    assert ids(found)[:4] == [
        "S12-DEPENDS_ON-S11", "S11-DEPENDS_ON-S04",
        "S04-DEPENDS_ON-S08", "S08-DEPENDS_ON-S09",
    ]
    assert found[3].evidence_ids == (
        "SC08", "D02-C001", "D13-C002", "D13-C003", "D15-C002")
    assert found[3].kind == "graph_fact"


def test_reach_returns_every_dependency_that_leads_to_s09(fake):
    found = retrieval.reach("S09", ROLE)
    assert ids(found) == [
        "S01-DEPENDS_ON-S02", "S02-DEPENDS_ON-S04", "S04-DEPENDS_ON-S08",
        "S08-DEPENDS_ON-S09", "S11-DEPENDS_ON-S04", "S12-DEPENDS_ON-S11",
    ]
    assert {r.evidence_ids[0] for r in found} == {
        "SC01", "SC02", "SC04", "SC08", "SC11", "SC12"}


def test_about_starts_with_the_record_and_names_superseded_documents(fake):
    found = retrieval.about("S09", ROLE)
    assert found[0].result_id == "S09" and found[0].evidence_ids == ("SC09",)
    legacy = next(r for r in found if r.result_id == "D05-DESCRIBES-S09")
    assert "Superseded" in legacy.content and legacy.evidence_ids == ("D05",)


def test_a_question_that_names_nothing_gets_nothing_from_the_graph(fake):
    assert retrieval.retrieve_graph(
        "Which customer has the Platinum SLA?", ROLE) == []


def test_only_current_vectors_are_loaded(tmp_path, monkeypatch):
    from meridian.ingestion import load_documents

    chunks = load_documents()
    store = tmp_path / "embeddings.json"
    store.write_text(json.dumps({
        embeddings.key(chunks[0].text): [1.0],
        embeddings.key(chunks[1].text + " edited"): [2.0],
    }), encoding="utf-8")
    monkeypatch.setattr(embeddings, "STORE", store)
    assert embeddings.load_vectors() == {chunks[0].chunk_id: [1.0]}


# ---------- Neo4j and the embedding model needed ----------

def test_database_search_matches_the_recorded_results(live):
    recorded = fake_graph.FakeGraph()
    for question in json.loads(evaluation.QUESTIONS.read_text("utf-8")):
        text = question["question"]
        for kind, index, query in (
                ("VECTOR", "chunk_embedding", embeddings.embed([text])[0]),
                ("FULLTEXT", "chunk_text", fake_graph.words(text))):
            live_ids = ids(retrieval.passages(kind, index, query, ROLE, 5))
            fake_query = text if kind == "VECTOR" else query
            fake_rows = recorded.search(
                f"{kind} INDEX", target=fake_query,
                allowed=retrieval.ROLE_CLASSES[ROLE], k=5)
            assert live_ids == [row["id"] for row in fake_rows], text


@pytest.mark.parametrize("query, parameters", [
    (retrieval.NAMES, {}),
    (retrieval.ABOUT, {"id": "S09"}),
    (retrieval.ABOUT, {"id": "IN01"}),
    (retrieval.ABOUT, {"id": "T02"}),
    (retrieval.ABOUT, {"id": "D05"}),
    (retrieval.ABOUT, {"id": "C04"}),
    (retrieval.PATH, {"a": "S12", "b": "S09", "allowed": ["Internal"]}),
    (retrieval.PATH, {"a": "S09", "b": "S12", "allowed": ["Internal"]}),
    (retrieval.REACH, {"id": "S09", "allowed": ["Internal"]}),
    (retrieval.REACH, {"id": "S10", "allowed": ["Internal"]}),
])
def test_database_gives_the_same_rows_as_the_stand_in(live, query, parameters):
    from meridian import graph

    expected = fake_graph.FakeGraph().fetch(query, **parameters)
    assert fake_graph.rows(graph.fetch(query, **parameters)) == fake_graph.rows(expected)


def test_live_scoreboard_matches_the_book(live):
    for name, retrieve in RETRIEVERS.items():
        table = evaluation.run_evaluation(retrieve, ROLE)
        assert [row["found"] for row in table.values()] == EXPECTED[name], name
