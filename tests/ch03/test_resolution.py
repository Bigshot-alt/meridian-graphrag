"""Checks for name resolution and the catalog check."""
from pathlib import Path

import pytest

import meridian.resolution as resolution

from meridian.extraction import Candidate, extract, scripted
from meridian.ingestion import SourceError, load_documents
from meridian.resolution import (
    load_catalog, normalize, resolve, resolve_candidates, suggestions,
)

SCRIPT = Path(__file__).parent / "scripted_model.json"


def candidate(kind, subject, obj, chunk_id="D99-C001"):
    return Candidate(kind, subject, obj, "quote", chunk_id, chunk_id[:3])


@pytest.fixture(scope="module")
def outcome():
    candidates, _ = extract(load_documents(), scripted(SCRIPT), pause=0)
    return resolve_candidates(candidates)


def test_normalize_changes_format_and_keeps_words():
    assert normalize("  INVENTORY-API ") == "inventory api"
    assert normalize("the Inventory_Catalog") == "inventory catalog"
    assert normalize("Inventory API") != normalize("Inventory Catalog")


@pytest.mark.parametrize("mention, expected", [
    ("S09", "S09"),
    ("Inventory API", "S09"),
    ("S09 Inventory API", "S09"),
    ("the inventory-api", "S09"),
    ("Inventory Catalog", "S10"),
    ("S09 Inventory Catalog", None),
    ("S08 and S09", None),
    ("S13", None),
    ("Inventory", None),
    ("stock-api", None),
])
def test_resolve_before_any_alias_is_registered(mention, expected):
    names, _ = load_catalog()
    assert resolve(mention, names) == expected


def test_similar_names_are_suggested_and_never_merged():
    names, _ = load_catalog()
    assert suggestions("Inventory", names) == ["S09", "S10"]
    assert resolve("Inventroy API", names) is None
    assert "S09" in suggestions("Inventroy API", names)


def test_scripted_run_gives_the_printed_numbers(outcome):
    records, aliases, review = outcome
    _, edges = load_catalog()
    assert len(records) == 22
    assert {(r.subject_id, r.object_id) for r in records} == edges
    assert [a["alias"] for a in aliases] == [
        "stock-api", "inventory-api", "stock service",
    ]
    assert {a["service_id"] for a in aliases} == {"S09"}
    assert sorted(item["reason"] for item in review) == [
        "direction is the reverse of the catalog",
        "direction is the reverse of the catalog",
        "name already belongs to S10",
        "name does not identify one service",
    ]


def test_evidence_from_two_chunks_is_kept_on_one_record(outcome):
    records, _, _ = outcome
    d13 = [r for r in records
           if (r.subject_id, r.object_id, r.source_id) == ("S08", "S09", "D13")]
    assert [r.evidence_chunk_ids for r in d13] == [("D13-C002", "D13-C003")]


def test_registered_alias_resolves_and_cannot_be_moved():
    records, aliases, review = resolve_candidates([
        candidate("ALIAS_OF", "stock-api", "S09 Inventory API"),
        candidate("ALIAS_OF", "stock-api", "S10"),
        candidate("ALIAS_OF", "S10", "Inventory API"),
        candidate("ALIAS_OF", "warehouse-api", "Warehouse Service"),
        candidate("DEPENDS_ON", "S08", "stock-api"),
    ])
    assert [a["alias"] for a in aliases] == ["stock-api"]
    assert [(r.subject_id, r.object_id) for r in records] == [("S08", "S09")]
    assert [item["reason"] for item in review] == [
        "name already belongs to S09",
        "name already belongs to S10",
        "alias points to no known service",
    ]


def test_claims_the_catalog_does_not_hold_are_never_accepted():
    records, _, review = resolve_candidates([
        candidate("DEPENDS_ON", "S09", "S08"),
        candidate("DEPENDS_ON", "S07", "S06"),
        candidate("DEPENDS_ON", "S09", "S09"),
        candidate("DEPENDS_ON", "C01", "S09"),
    ])
    assert records == []
    assert [item["reason"] for item in review] == [
        "direction is the reverse of the catalog",
        "dependency is not in the catalog",
        "dependency is not in the catalog",
        "name does not identify one service",
    ]


def decide(tmp_path, monkeypatch, *rows):
    file = tmp_path / "decisions.csv"
    header = "mention,decision,service_id,reviewer_id,decided_on,reason"
    file.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    monkeypatch.setattr(resolution, "DECISIONS", file)


def test_shipped_decisions_file_is_empty():
    assert resolution.load_decisions() == ({}, set())


def test_a_rejected_name_is_never_resolved_or_registered(tmp_path, monkeypatch):
    decide(tmp_path, monkeypatch, "inventory,reject,,P06,2026-10-02,ambiguous")
    records, aliases, review = resolve_candidates([
        candidate("DEPENDS_ON", "S08", "Inventory"),
        candidate("ALIAS_OF", "inventory", "S09"),
    ])
    assert records == [] and aliases == []
    assert [item["reason"] for item in review] == [
        "name rejected by a reviewer", "name rejected by a reviewer",
    ]
    assert "suggestions" not in review[1]


def test_an_accepted_former_name_keeps_old_documents_resolving(
        tmp_path, monkeypatch):
    decide(tmp_path, monkeypatch,
           "Stock Lookup Service,accept,S09,P02,2026-10-03,former name")
    records, _, review = resolve_candidates([
        candidate("DEPENDS_ON", "S08", "S09 Stock Lookup Service"),
        candidate("DEPENDS_ON", "S08", "stock lookup service"),
    ])
    assert review == []
    assert [(r.subject_id, r.object_id) for r in records] == [("S08", "S09")]


@pytest.mark.parametrize("row", [
    "Inventory Catalog,accept,S09,P02,2026-10-03,would merge two services",
    "stock-api,accept,S13,P02,2026-10-03,no such service",
    "stock-api,maybe,S09,P02,2026-10-03,not a decision",
])
def test_a_decision_that_cannot_be_right_stops_the_run(
        tmp_path, monkeypatch, row):
    decide(tmp_path, monkeypatch, row)
    with pytest.raises(SourceError):
        resolve_candidates([])
