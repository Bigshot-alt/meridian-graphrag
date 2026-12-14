"""Checks for the graph loader and for every query printed in Chapter 3.

The first group needs no database. The second group runs against Neo4j and
is skipped when the database is not running. It expects the scripted results:
    python -m meridian.extraction tests/ch03/scripted_model.json
    python -m meridian.resolution
    python -m meridian.graph
"""
import csv
from collections import deque
from pathlib import Path

import pytest

from ch03_queries import LINK_COUNTS, NODE_COUNTS, QUERIES
from meridian.extraction import extract, scripted
from meridian.graph import (
    CHECKS, COUNTS, KEYS, LINKS, build_graph, collect, connect, dangling,
    failed_checks, fetch, link_query, node_query, read_jsonl,
)
from meridian.ingestion import load_documents, load_source_documents
from meridian.resolution import resolve_candidates

HERE = Path(__file__).parent
RECORDS = HERE.parents[1] / "data" / "records"


def table(name):
    with (RECORDS / f"{name}.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


SERVICES = {row["service_id"]: row for row in table("service_catalog")}
NEEDS = {
    sid: [d for d in row["dependency_ids"].split(";") if d]
    for sid, row in SERVICES.items()
}
NAMES = {sid: row["service_name"] for sid, row in SERVICES.items()}


def named(ids):
    return [[sid, NAMES[sid]] for sid in sorted(ids)]


@pytest.fixture(scope="module")
def prepared():
    """These tests read data/processed and expect the scripted results."""
    try:
        ready = (len(read_jsonl("graph_records.jsonl")) == NODE_COUNTS["Fact"]
                 and len(read_jsonl("aliases.jsonl")) == 3)
    except FileNotFoundError:
        ready = False
    if not ready:
        pytest.fail(
            "The graph tests need the scripted results. Run:\n"
            "  python -m meridian.ingestion\n"
            "  python -m meridian.extraction tests/ch03/scripted_model.json\n"
            "  python -m meridian.resolution",
            pytrace=False,
        )


# ---------- no database needed ----------

def test_rows_match_the_counts_printed_in_the_book(prepared):
    nodes, links = collect()
    assert {k: len(v) for k, v in nodes.items()} == {
        label: NODE_COUNTS[label] for label in KEYS
    }
    assert {k: len(v) for k, v in links.items()} == {
        kind: LINK_COUNTS[kind] for kind in LINKS
    }
    assert sum(NODE_COUNTS.values()) == 161
    assert sum(LINK_COUNTS.values()) == 99


def test_every_link_has_both_ends_and_a_missing_end_is_reported(prepared):
    nodes, links = collect()
    assert dangling(nodes, links) == []
    links["DEPENDS_ON"].append({"start": "S09", "end": "S13", "properties": {}})
    assert dangling(nodes, links) == ["DEPENDS_ON S09 -> S13"]


def test_a_recorded_healthy_service_is_not_marked_affected(prepared):
    _, links = collect()
    affected = {(row["start"], row["end"]) for row in links["AFFECTED"]}
    assert ("IN03", "S11") in affected and ("IN03", "S04") not in affected


def test_loading_statements_merge_on_the_identifier():
    assert node_query("Service").startswith(
        "UNWIND $rows AS row MERGE (n:Service {service_id: row.service_id})"
    )
    assert "MERGE (a)-[r:DEPENDS_ON]->(b)" in link_query("DEPENDS_ON")
    assert "{source_id: row.properties.source_id}" in link_query("ON_CALL_FOR")
    assert "CREATE" not in node_query("Chunk") + link_query("USES")


def test_printed_results_agree_with_the_source_tables():
    """Recompute each printed result from the CSV files, without Cypher."""
    assert QUERIES["1"]["rows"] == named(NEEDS["S08"])
    assert QUERIES["2"]["rows"] == named(
        sid for sid, needs in NEEDS.items() if "S04" in needs
    )
    assert QUERIES["3"]["rows"] == [
        [row["service_name"], row["team_name"], row["owner_name"]]
        for row in (SERVICES["S05"], SERVICES["S06"])
    ]
    # breadth-first search against the arrows, at most four hops
    reached, frontier = {}, deque([("S09", 0)])
    while frontier:
        current, hops = frontier.popleft()
        for sid, needs in NEEDS.items():
            if current in needs and sid not in reached and hops < 4:
                reached[sid] = hops + 1
                frontier.append((sid, hops + 1))
    assert QUERIES["4"]["rows"] == named(reached)
    # shortest path S12 -> S09 along the arrows, and proof that it is unique
    paths, frontier = [], deque([["S12"]])
    while frontier and not paths:
        for _ in range(len(frontier)):
            path = frontier.popleft()
            if path[-1] == "S09":
                paths.append(path)
            frontier.extend(path + [n] for n in NEEDS[path[-1]])
    assert len(paths) == 1
    assert QUERIES["5"]["rows"] == [[paths[0], len(paths[0]) - 1]]
    customers = {row["customer_id"]: row for row in table("customers")}
    in01 = next(r for r in table("incidents") if r["incident_id"] == "IN01")
    assert QUERIES["6"]["rows"] == [
        [cid, customers[cid]["customer_name"], customers[cid]["sla_tier"]]
        for cid in sorted(in01["affected_customer_ids"].split(";"))
    ]
    runbooks = [
        doc for doc in load_source_documents()
        if doc.metadata["Type"] == "Runbook"
        and doc.metadata["Status"] == "Current"
        and "S09" in doc.metadata.get("Services", "")
    ]
    assert QUERIES["7"]["rows"] == [
        [d.document_id, d.title, d.metadata.get("Supersedes")] for d in runbooks
    ]
    candidates, _ = extract(
        load_documents(), scripted(HERE / "scripted_model.json"), pause=0
    )
    records, _, _ = resolve_candidates(candidates)
    assert QUERIES["8"]["rows"] == sorted(
        ([r.source_id, chunk] for r in records
         if (r.subject_id, r.object_id) == ("S08", "S09")
         for chunk in r.evidence_chunk_ids),
        key=lambda row: row[1],
    )


# ---------- Neo4j needed ----------

@pytest.fixture(scope="module")
def graph(prepared):
    try:
        with connect() as driver:
            driver.verify_connectivity()
    except Exception as error:
        pytest.skip(f"Neo4j is not running: {type(error).__name__}")
    build_graph()


def counts():
    return [{r["name"]: r["total"] for r in fetch(q)} for q in COUNTS]


def test_loaded_graph_has_the_printed_counts(graph):
    assert counts() == [NODE_COUNTS, LINK_COUNTS]


def test_loading_twice_changes_nothing(graph):
    build_graph()
    assert counts() == [NODE_COUNTS, LINK_COUNTS]


@pytest.mark.parametrize("number", sorted(QUERIES))
def test_printed_query_returns_the_printed_rows(graph, number):
    query = QUERIES[number]
    rows = fetch(query["cypher"])
    assert [[row[c] for c in query["columns"]] for row in rows] == query["rows"]


def test_quality_checks_pass(graph):
    assert len(CHECKS) == 5 and failed_checks() == {}


def test_quality_checks_notice_a_fact_without_evidence(graph):
    fetch("CREATE (:Fact {fact_id: 'F-TEST', subject_id: 'S09', "
          "object_id: 'S08', loaded_at: 'old'})")
    assert failed_checks() == {
        "Every fact has evidence": ["F-TEST"],
        "Every fact matches a dependency": ["F-TEST"],
    }
    build_graph()
    assert failed_checks() == {}


def test_reload_removes_what_the_sources_no_longer_contain(graph):
    fetch("""
        MATCH (a:Service {service_id: 'S09'}), (b:Service {service_id: 'S01'})
        CREATE (a)-[:DEPENDS_ON {loaded_at: 'old'}]->(b)
        CREATE (:Service {service_id: 'S99', name: 'Gone', loaded_at: 'old'})
    """)
    assert counts()[0]["Service"] == 13
    build_graph()
    assert counts() == [NODE_COUNTS, LINK_COUNTS]
    assert fetch("MATCH (s:Service {service_id: 'S99'}) RETURN s") == []


def test_dates_are_stored_as_dates(graph):
    on_call = """
        MATCH (p:Person)-[r:ON_CALL_FOR]->(:Team {team_id: 'T02'})
        WHERE r.coverage_start <= datetime($at) AND datetime($at) < r.coverage_end
        RETURN p.name AS name"""
    assert fetch(on_call, at="2026-09-18T12:00:00Z") == [{"name": "Daniel Reed"}]
    assert fetch(on_call, at="2026-10-28T12:00:00Z") == []
    newer = fetch("MATCH (d:Document) WHERE d.published_at > date('2026-09-18') "
                  "RETURN d.document_id AS id ORDER BY id")
    assert [row["id"] for row in newer] == ["D09", "D10"]
