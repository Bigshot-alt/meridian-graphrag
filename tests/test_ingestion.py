"""Tests for document and record preparation (Chapter 3)."""
import pytest

from meridian import ingestion
from meridian.ingestion import (
    SourceError, chunk_document, clean_text, load_documents,
    load_records, load_source_documents, parse_document, split_long,
)


def test_every_document_is_parsed():
    docs = load_source_documents()
    assert [d.document_id for d in docs] == [f"D{n:02d}" for n in range(1, 26)]
    d01 = docs[0]
    assert d01.title == "Inventory API Recovery"
    assert d01.metadata["Supersedes"] == "D05"
    assert d01.metadata["Classification"] == "Internal"


def test_chunks_are_traceable_and_stable():
    first, second = load_documents(), load_documents()
    assert first == second                       # same input, same chunks
    ids = [c.chunk_id for c in first]
    assert len(ids) == len(set(ids))
    for chunk in first:
        assert chunk.chunk_id.startswith(chunk.document_id + "-C")
        assert chunk.text.strip()
    d01 = [c for c in first if c.document_id == "D01"]
    assert [c.chunk_index for c in d01] == list(range(len(d01)))
    assert d01[0].chunk_id == "D01-C001"


def test_no_sentence_is_split_and_tables_stay_whole():
    chunks = load_documents()
    approval = [c for c in chunks if "Obtain SRE approval" in c.text]
    assert len(approval) == 1
    assert approval[0].text.endswith("controlled restart of S09.")
    table = [c for c in chunks if c.document_id == "D13" and "| Service |" in c.text]
    assert len(table) == 1 and table[0].text.count("\n|") == 14   # header, rule, 12 rows


def test_classification_travels_with_each_chunk():
    by_doc = {}
    for chunk in load_documents():
        by_doc.setdefault(chunk.document_id, set()).add(chunk.classification)
    assert by_doc["D12"] == {"Restricted"}
    assert by_doc["D24"] == {"Confidential"}
    assert by_doc["D01"] == {"Internal"}


def test_similar_services_stay_separate():
    text = " ".join(c.text for c in load_documents() if c.document_id == "D14")
    assert "S09 Inventory API" in text and "S10 Inventory Catalog" in text


def test_cleaning_keeps_meaning():
    assert clean_text("Do  not restart   S08.\r\n\r\n\r\n\r\nNext.") == "Do not restart S08.\n\nNext."
    assert clean_text("| a   | b |") == "| a   | b |"   # table spacing untouched


def test_long_paragraph_splits_only_between_sentences():
    sentence = "Check S09 health before any restart. "
    parts = split_long((sentence * 60).strip())
    assert len(parts) > 1
    assert all(len(p) <= ingestion.MAX_CHUNK and p.endswith(".") for p in parts)
    with pytest.raises(SourceError):
        split_long("x" * 1300 + ". short.")


def test_bad_sources_are_rejected(tmp_path):
    bad = tmp_path / "D99.md"
    bad.write_bytes("# Title\n\nDocument ID: D99\nCaf\xe9".encode("cp1252"))
    with pytest.raises(SourceError, match="not valid UTF-8"):
        parse_document(bad)
    bad.write_text("# Title\n\nDocument ID: D98\nType: Runbook\nOwner: P01\n"
                   "Published: 2026-01-01\nClassification: Internal\nStatus: Current\n\n## A\n\nText.",
                   encoding="utf-8")
    with pytest.raises(SourceError, match="claims D98"):
        parse_document(bad)
    bad.write_text("# Title\n\nDocument ID: D99\n\n## A\n\nText.", encoding="utf-8")
    with pytest.raises(SourceError, match="missing"):
        parse_document(bad)


def test_records_load_and_validate(tmp_path, monkeypatch):
    tables = load_records()
    assert {name: len(rows) for name, rows in tables.items()} == {
        "service_catalog": 12, "incidents": 3, "customers": 4, "on_call": 6}
    sc09 = next(r for r in tables["service_catalog"] if r["record_id"] == "SC09")
    assert (sc09["service_id"], sc09["dependency_ids"], sc09["owner_id"]) == ("S09", "S10", "P02")
    # a catalog that points at a service that does not exist must be refused
    for path in ingestion.RECORDS.glob("*.csv"):
        text = path.read_text(encoding="utf-8")
        if path.name == "service_catalog.csv":
            text = text.replace("High,S10,", "High,S13,")
        (tmp_path / path.name).write_text(text, encoding="utf-8")
    monkeypatch.setattr(ingestion, "RECORDS", tmp_path)
    with pytest.raises(SourceError, match="unknown S13"):
        load_records()


def test_identical_documents_are_reported(tmp_path, monkeypatch, capsys):
    for path in sorted(ingestion.DOCUMENTS.glob("D0[12].md")):
        (tmp_path / path.name).write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    copy = (tmp_path / "D01.md").read_text(encoding="utf-8").replace("Document ID: D01", "Document ID: D03")
    (tmp_path / "D03.md").write_text(copy, encoding="utf-8")
    monkeypatch.setattr(ingestion, "DOCUMENTS", tmp_path)
    assert len(load_source_documents()) == 3            # nothing is silently dropped
    assert "D03 has the same content as D01" in capsys.readouterr().out
