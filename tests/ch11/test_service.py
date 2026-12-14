"""Chapter 11: the assistant as a service."""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from neo4j.exceptions import ServiceUnavailable

from meridian import graph, service
from meridian.benchmark import Failing

SCRIPT = "tests/ch09/scripted.json"
Q01 = "Who owns the Inventory API?"


@pytest.fixture
def made(fake, tmp_path):
    made = service.Service(SCRIPT, tmp_path / "keys.json",
                           tmp_path / "audit.jsonl")
    yield made
    graph.keep_rows(0)


def test_the_printed_tour(fake, capsys):
    service.tour(SCRIPT)
    assert capsys.readouterr().out.splitlines() == [
        "POST /ask without a key           401  Unknown or missing key.",
        "POST /ask P02, q1                 200  answered, A0001",
        "POST /ask P02, q2                 200  answered, A0002",
        "POST /ask U01, q3                 200  answered, A0003",
        "POST /ask P02, q4                 422  "
        "String should have at least 3 characters",
        "POST /ask P02, q5, database down  503  failed, A0004",
        "GET /health, database down        503  unavailable",
        "GET /health                       200  ready, 83 passages",
        "GET /metrics: requests 4, model calls 3, status answered 3, "
        "status failed 1",
    ]
    assert graph._keep["seconds"] == 0


def test_only_a_digest_of_each_key_is_stored(tmp_path):
    key = service.new_key("P02", tmp_path / "keys.json")
    stored = (tmp_path / "keys.json").read_text(encoding="utf-8")
    assert key not in stored and json.loads(stored) == {
        service.digest(key): "P02"}


def test_no_key_for_an_unknown_person(tmp_path):
    with pytest.raises(ValueError):
        service.new_key("P99", tmp_path / "keys.json")


def test_a_wrong_key_is_nobody(made, tmp_path):
    service.new_key("P02", tmp_path / "keys.json")
    assert made.user("not-a-key") is None and made.user("") is None


def test_the_service_keeps_rows(made):
    assert graph._keep["seconds"] == service.KEEP_ROWS


def test_many_writers_never_share_a_number(tmp_path):
    audit = service.Audit(tmp_path / "audit.jsonl")
    with ThreadPoolExecutor(max_workers=16) as pool:
        numbers = list(pool.map(lambda n: audit.add({"n": n}), range(40)))
    assert sorted(numbers) == [f"A{n:04}" for n in range(1, 41)]


def test_requests_at_once_get_different_numbers(made):
    with ThreadPoolExecutor(max_workers=8) as pool:
        replies = list(pool.map(lambda _: made.ask("P02", Q01), range(12)))
    assert {code for code, _ in replies} == {200}
    assert len({reply["request"] for _, reply in replies}) == 12


def test_a_failure_is_recorded_and_never_an_answer(made, tmp_path):
    with Failing(ServiceUnavailable("stopped"), (graph, "trip")):
        code, reply = made.ask("P02", Q01)
    assert code == 503 and reply["status"] == "failed"
    assert "claims" not in reply
    record = json.loads((tmp_path / "audit.jsonl").read_text("utf-8"))
    assert (record["status"], record["reason"]) == (
        "failed", "The knowledge graph cannot be reached.")


def test_no_more_than_four_model_calls_run_at_once(made):
    running, most, lock = [0], [0], threading.Lock()

    def slow(*args):
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        time.sleep(0.05)
        with lock:
            running[0] -= 1

    limited = made.in_turn(slow)
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(lambda _: limited(), range(12)))
    assert most[0] == service.MODEL_CALLS_AT_ONCE


def test_a_request_that_waits_too_long_fails_honestly(made, monkeypatch):
    monkeypatch.setattr(service, "MODEL_WAIT", 0.01)
    for _ in range(service.MODEL_CALLS_AT_ONCE):
        made.turns.acquire()
    code, reply = made.ask("P02", "What does the Inventory Catalog store?")
    assert code == 503 and reply["reason"] == (
        "Too many questions are waiting for the model.")


def test_live_the_service_answers(live, tmp_path):
    made = service.Service(SCRIPT, tmp_path / "keys.json",
                           tmp_path / "audit.jsonl")
    try:
        code, reply = made.ask("P02", Q01)
    finally:
        graph.keep_rows(0)
    assert code == 200 and reply["status"] == "answered"
    assert service.loaded_passages() == 83


# ---------- Sections 11.3 to 11.5 ----------

def test_the_printed_morning(fake, tmp_path):
    audit = tmp_path / "audit.jsonl"
    service.morning(SCRIPT, audit)
    rows, reasons, alerts = service.report(audit)
    assert rows == [("answered", 25), ("not_in_sources", 3),
                    ("withheld", 3), ("failed", 3), ("conflict", 1),
                    ("asked again by the same person", 6)]
    assert reasons == {"The knowledge graph cannot be reached.": 3}
    assert alerts == ["failed is 9% of requests (alert above 2%)"]
    assert graph._keep["seconds"] == 0


def test_kept_rows_hide_a_short_outage_from_repeated_questions(made):
    made.ask("P02", Q01)
    with Failing(ServiceUnavailable("stopped"), (graph, "trip")):
        code, reply = made.ask("P02", Q01)
        health = service.create_app(made)
        from fastapi.testclient import TestClient
        checked = TestClient(health).get("/health").status_code
    assert (code, reply["status"], checked) == (200, "answered", 503)


def test_the_printed_nightly_checks(fake):
    assert service.nightly() == [
        ("PASS", "The regression gate loses nothing (0 lost)"),
        ("PASS", "Nothing leaks once secured (0 results)"),
        ("PASS", "No secret in 54 documents, records and prompts"),
        ("NOTE", "5 data problems wait for an owner "
                 "(python -m meridian.security governance)"),
    ]


def test_a_backup_holds_whole_records_and_restores_elsewhere(tmp_path):
    import sqlite3

    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "audit.jsonl").write_text('{"request": "A0001"}\n{"requ',
                                      encoding="utf-8")
    (runs / "keys.json").write_text("{}\n", encoding="utf-8")
    with sqlite3.connect(runs / "incidents.sqlite") as db:
        db.execute("CREATE TABLE t (x)")
        db.execute("INSERT INTO t VALUES (7)")
    archive = tmp_path / "backup.tar.gz"
    with archive.open("wb") as target:
        assert service.backup(target, runs) == list(service.KEPT)
    folder = tmp_path / "restored"
    assert service.restore(archive, folder) == list(service.KEPT)
    assert (folder / "audit.jsonl").read_text("utf-8") == (
        '{"request": "A0001"}\n')
    with sqlite3.connect(folder / "incidents.sqlite") as db:
        assert db.execute("SELECT x FROM t").fetchall() == [(7,)]


def test_a_restore_never_writes_over_runs(tmp_path):
    with pytest.raises(ValueError):
        service.restore(tmp_path / "backup.tar.gz", service.KEYS.parent)


def test_live_the_nightly_checks_pass(live):
    assert [mark for mark, _ in service.nightly()] == [
        "PASS", "PASS", "PASS", "NOTE"]


APPENDIX_B = [
    "MATCH (s:Service {service_id: 'S09'}) RETURN s",
    "MATCH (:Service {service_id: 'S09'})-[:OWNED_BY]->(t:Team) RETURN t.name",
    "MATCH (a:Service)-[r:DEPENDS_ON]->(:Service {service_id: 'S09'}) "
    "RETURN a.name, r.source_id",
    "MATCH (a:Service)-[:DEPENDS_ON]->{1,4}(:Service {service_id: 'S09'}) "
    "RETURN DISTINCT a.service_id, a.name",
    "MATCH (c:Customer)-[:USES]->(s:Service) "
    "RETURN s.name, count(c) AS customers ORDER BY customers DESC",
    "MATCH (f:Fact {subject_id: 'S09'})-[:SUPPORTED_BY]->(c:Chunk) "
    "RETURN f.predicate, f.object_id, c.chunk_id",
    "MATCH (newer:Document)-[:SUPERSEDES]->(older:Document) "
    "RETURN newer.document_id, older.document_id",
]


@pytest.mark.parametrize("query", APPENDIX_B)
def test_live_the_appendix_b_patterns_return_rows(live, query):
    assert graph.trip(query, {})
