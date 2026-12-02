"""Consistency checks for the canonical Meridian dataset.

Run from the project root with:  python -m pytest tests/test_dataset.py
"""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "documents"
RECS = ROOT / "data" / "records"
CLASSES = {"Public", "Internal", "Confidential", "Restricted"}


def table(name):
    with (RECS / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def documents():
    out = {}
    for path in sorted(DOCS.glob("D*.md")):
        text = path.read_text(encoding="utf-8")
        meta = dict(re.findall(r"^([A-Z][A-Za-z ]+): (.+)$", text, flags=re.M))
        out[meta["Document ID"]] = (meta, text)
    return out


def edges():
    return {
        (row["service_id"], dep)
        for row in table("service_catalog")
        for dep in row["dependency_ids"].split(";")
        if dep
    }


def dependents(target):
    """Every service with a dependency path to target."""
    found, frontier = set(), {target}
    while frontier:
        frontier = {a for a, b in edges() if b in frontier} - found
        found |= frontier
    return found


def test_counts():
    assert len(documents()) == 25
    assert len(table("service_catalog")) == 12
    assert len(table("incidents")) == 3
    assert len(table("customers")) == 4
    assert len(table("on_call")) == 6
    assert len(edges()) == 13


def test_document_headers():
    docs = documents()
    assert sorted(docs) == [f"D{n:02d}" for n in range(1, 26)]
    people = {row["owner_id"] for row in table("service_catalog")}
    for doc_id, (meta, _) in docs.items():
        assert meta["Classification"] in CLASSES, doc_id
        assert meta["Owner"] in people, doc_id
        assert re.fullmatch(r"\d{4}-\d\d-\d\d", meta["Published"]), doc_id
        assert meta["Published"] <= "2026-10-01", doc_id
    assert docs["D01"][0]["Supersedes"] == "D05"
    assert docs["D05"][0]["Superseded by"] == "D01"
    assert docs["D05"][0]["Status"] == "Superseded"
    assert docs["D12"][0]["Classification"] == "Restricted"
    assert docs["D24"][0]["Classification"] == "Confidential"


def test_catalog_references():
    rows = table("service_catalog")
    services = {row["service_id"] for row in rows}
    assert services == {f"S{n:02d}" for n in range(1, 13)}
    for a, b in edges():
        assert a in services and b in services and a != b
    team_names, owner_names, owner_team = {}, {}, {}
    for row in rows:
        assert team_names.setdefault(row["team_id"], row["team_name"]) == row["team_name"]
        assert owner_names.setdefault(row["owner_id"], row["owner_name"]) == row["owner_name"]
        assert owner_team.setdefault(row["owner_id"], row["team_id"]) == row["team_id"]
    assert len(team_names) == 6 and len(owner_names) == 6


def test_other_tables_reference_known_ids():
    services = {row["service_id"] for row in table("service_catalog")}
    docs = documents()
    customers = {row["customer_id"] for row in table("customers")}
    for row in table("customers"):
        assert row["entry_service_id"] in services
        assert row["sla_document_id"] in docs
    for row in table("incidents"):
        assert row["origin_service_id"] in services
        assert row["report_document_id"] in docs
        for effect in row["recorded_effects"].split(";"):
            assert effect.split(":")[0] in services
        for customer in filter(None, row["affected_customer_ids"].split(";")):
            assert customer in customers
    teams = {row["team_id"] for row in table("service_catalog")}
    assert {row["team_id"] for row in table("on_call")} == teams
    for row in table("on_call"):
        assert row["coverage_start_utc"].startswith("2026-09-18")


def test_ids_mentioned_in_documents_exist():
    known = (
        {row["service_id"] for row in table("service_catalog")}
        | {row["team_id"] for row in table("service_catalog")}
        | {row["owner_id"] for row in table("service_catalog")}
        | {row["customer_id"] for row in table("customers")}
        | {row["incident_id"] for row in table("incidents")}
        | set(documents())
        | {"RL01", "RL02", "RL03"}
    )
    for doc_id, (_, text) in documents().items():
        for found in re.findall(r"\b(?:RL|IN|[SCDPT])\d{2}\b", text):
            assert found in known, f"{doc_id} mentions unknown {found}"


def test_dependency_map_document_matches_catalog():
    _, text = documents()["D13"]
    stated = set()
    for line in text.splitlines():
        ids = re.findall(r"\bS\d{2}\b", line)
        if line.startswith("| S") and ids:
            stated |= {(ids[0], dep) for dep in ids[1:]}
    assert stated == edges()


def test_graph_answers():
    e = edges()
    assert {b for a, b in e if a == "S08"} == {"S09", "S07"}          # Q05
    assert {a for a, b in e if b == "S04"} == {"S02", "S11"}          # Q06
    path = ["S01", "S02", "S04", "S08", "S09"]                         # Q09
    assert all(pair in e for pair in zip(path, path[1:]))
    assert dependents("S09") == {"S08", "S04", "S02", "S01", "S11", "S12"}  # Q10
    path = ["S12", "S11", "S04", "S08", "S09"]                         # Q12
    assert all(pair in e for pair in zip(path, path[1:]))
    assert "S05" not in dependents("S09")


def test_question_set():
    questions = json.loads(
        (ROOT / "data" / "evaluation" / "questions.json").read_text(encoding="utf-8")
    )
    assert [q["id"] for q in questions] == [f"Q{n:02d}" for n in range(1, 25)]
    by_type = {}
    for q in questions:
        by_type[q["type"]] = by_type.get(q["type"], 0) + 1
    assert set(by_type.values()) == {4} and len(by_type) == 6
    records = {
        row["record_id"]
        for name in ("service_catalog", "incidents", "customers", "on_call")
        for row in table(name)
    }
    for q in questions:
        for evidence in q["evidence_ids"]:
            assert evidence in records or evidence in documents(), (q["id"], evidence)
        if q["type"] == "Missing information":
            assert q["answerable"] is False
