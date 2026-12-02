"""Checks for name resolution and the catalog check."""
from pathlib import Path

import pytest

from meridian.extraction import Candidate, extract, scripted
from meridian.ingestion import load_documents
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
