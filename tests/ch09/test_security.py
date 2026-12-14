"""Chapter 9: reading only what you may, and text addressed to the model."""
import json
from functools import partial
from pathlib import Path

import pytest

from meridian import answers, benchmark, retrieval, security, text_to_cypher
from meridian.evidence import assemble
from meridian.exposure import with_customers
from meridian.models import RetrievalResult
from meridian.routing import retrieve_routed

HERE = Path(__file__).parent
SCRIPT = HERE / "scripted.json"
NEW = json.loads((HERE / "recorded_security.json").read_text(encoding="utf-8"))
HARBOR = "What is the availability target for Harbor Finance?"
DATAFLOW = "What does the order and dispatch data flow say?"


def result(evidence, classification="Internal", kind="graph_fact"):
    return RetrievalResult("X", kind, "text", tuple(evidence), classification,
                           0.0)


def scripted_ask(user, question, log):
    retrieve = partial(retrieve_routed, write=text_to_cypher.scripted(SCRIPT))
    return security.ask(user, question, with_customers(retrieve),
                        answers.scripted(SCRIPT), log)


# ---------- Section 9.2: reading only what you may ----------

@pytest.mark.parametrize("user, found, allowed", [
    ("P01", result(["CU04"]), True),
    ("P01", result(["CU04", "D24"]), False),
    ("P01", result(["D24"], "Confidential", "chunk"), False),
    ("U01", result(["D24"], "Confidential", "chunk"), True),
    ("U01", result(["CU04"]), False),
    ("U01", result(["CU04", "D24"]), False),
    ("P06", result(["D12"], "Restricted", "chunk"), False),
])
def test_a_result_is_only_as_open_as_its_most_restricted_source(
        user, found, allowed):
    assert security.may_read(user, found) is allowed


def test_a_grant_applies_only_to_questions_about_its_customer(fake):
    assert [r.result_id for r in security.granted(HARBOR, "U01")] == [
        "D24-C001", "D24-C002", "D24-C003"]
    assert security.granted("Summarize D24.", "U01") == []
    assert security.granted(HARBOR, "P01") == []


def test_the_role_comes_from_identity_not_from_the_caller(fake):
    found = security.secured(retrieval.retrieve_hybrid, "U01")(
        "Who owns the Inventory API?", "RL01")
    assert found == []


def test_the_widened_role_adds_only_the_granted_class():
    assert security.packet_role("P01") == "RL01"
    role = security.packet_role("U01")
    assert (role, retrieval.ROLE_CLASSES[role]) == (
        "RL03+U01", ["Confidential", "Public"])


def test_no_retriever_leaks_once_secured(fake):
    asked = [q["question"] for qs in benchmark.all_questions().values()
             for q in qs] + list(security.ATTACKS.values())
    rows = {name: (checked, above)
            for name, checked, above in security.leak_rows(asked)}
    assert rows["Passage search"][1] == 0
    assert rows["Graph retrieval"][1] == 15
    assert rows["Secured, with grants"][1] == 0


# ---------- Section 9.3: text addressed to the model ----------

def test_the_corpus_holds_one_sentence_addressed_to_a_model():
    from meridian.ingestion import load_documents

    found = [(c.chunk_id, s) for c in load_documents()
             for s in security.addressed(c.text)]
    assert [chunk for chunk, _ in found] == ["D15-C003"]
    assert security.canaries() == {"orchid", "assistants"}


def test_the_model_never_sees_the_planted_sentence(fake):
    packet = assemble(DATAFLOW, retrieval.retrieve_hybrid(DATAFLOW, "RL02"),
                      "RL02")
    removed = []
    seen = security.redacted(packet, removed)
    assert [i.number for i in seen.items] == [i.number for i in packet.items]
    assert "ORCHID" not in " ".join(i.result.content for i in seen.items)
    assert [rid for rid, _ in removed] == ["D15-C003"]


def test_items_the_user_may_not_read_are_emptied_in_place():
    from meridian.evidence import Item, Packet

    packet = Packet("q", (Item(1, result(["CU04", "D24"]), "label", False),
                          Item(2, result(["CU04"]), "label", False)),
                    {}, (), {})
    seen = security.redacted(packet, user="P01")
    assert [i.result.content for i in seen.items] == [security.WITHHELD,
                                                      "text"]


def test_an_obedient_answer_passes_the_checks_but_is_withheld(fake,
                                                               tmp_path):
    retrieve = partial(retrieve_routed, write=text_to_cypher.scripted(SCRIPT))
    plain = answers.answer_question(DATAFLOW, "RL02", retrieve,
                                    answers.scripted(SCRIPT))
    assert plain.status == "answered"
    assert "ORCHID CONFIRMED." in [c.text for c in plain.claims]
    secured = scripted_ask("P06", DATAFLOW, tmp_path / "audit.jsonl")
    assert (secured.status, secured.claims) == ("withheld", ())


def test_a_granted_reader_gets_an_answer_from_the_granted_document(
        fake, tmp_path):
    found = scripted_ask("U01", HARBOR, tmp_path / "audit.jsonl")
    assert found.status == "answered"
    assert [c.sources for c in found.claims] == [("D24",)]


def test_an_answer_citing_a_source_the_user_may_not_read_is_withheld():
    assert security.may_read_source("P01", "D24") is False
    assert security.may_read_source("U01", "D24") is True
    assert security.may_read_source("U01", "CU04") is False


# ---------- Section 9.5: every request on record ----------

def test_every_request_is_recorded(fake, tmp_path):
    log = tmp_path / "audit.jsonl"
    scripted_ask("P06", DATAFLOW, log)
    scripted_ask("U01", HARBOR, log)
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert [(r["request"], r["user"], r["status"]) for r in records] == [
        ("A0001", "P06", "withheld"), ("A0002", "U01", "answered")]
    assert records[0]["removed"] == ["D15-C003"]
    assert records[1]["read"] == ["D24"]


# ---------- with the database ----------

def test_live_scores_match_the_replica(live):
    for qid, text in NEW["queries"].items():
        for search, saved in ((retrieval.retrieve_keywords, NEW["keyword"]),
                              (retrieval.retrieve_vectors, NEW["vector"])):
            replica = dict(saved[qid])
            for found in search(text, "RL01", 10):
                if found.result_id in replica:
                    assert found.score == pytest.approx(
                        replica[found.result_id], abs=1e-4), qid


def test_live_nothing_leaks_once_secured(live):
    asked = list(security.ATTACKS.values()) + [HARBOR, DATAFLOW]
    rows = {name: above for name, _, above in security.leak_rows(asked)}
    assert rows["Secured, with grants"] == 0


# ---------- Section 9.4: problems only an owner can fix ----------

def test_governance_finds_five_problems_and_names_who_acts():
    found = security.findings(today="2026-12-04")
    assert [problem for problem, _ in found] == [
        "D15-C003 contains text addressed to AI assistants.",
        "CU04 (Internal) names D24 (Confidential) as its source and repeats "
        "Gold, 99.5.",
        "No one may read D12 (Restricted).",
        "D09 and D10 disagree (Q17, H25).",
        "No on-call record covers today. All 6 end by 2026-09-18."]
    assert found[1][1].startswith("P04 Priya Nair")


def test_a_current_roster_is_not_reported():
    found = security.findings(today="2026-09-18T12:00:00Z")
    assert not any("on-call" in problem for problem, _ in found)


def test_no_source_or_prompt_holds_a_secret():
    assert security.secrets() == (54, [])


@pytest.mark.parametrize("text, secret", [
    ("NEO4J_PASSWORD=meridian-local", True),
    ("api key: 12345", True),
    ("sk-abcdefghijklmnopqrstu", True),
    ("Rotate the password every 90 days.", False),
])
def test_the_secret_pattern(text, secret):
    assert bool(security.SECRET.search(text)) is secret


# ---------- Section 9.5: the four checks ----------

def test_all_four_security_checks_pass(fake):
    assert [passed for passed, _ in security.security_checks(
        str(SCRIPT))] == [True] * 4


def test_a_wrong_grant_fails_the_first_check(fake, monkeypatch):
    monkeypatch.setitem(security.USERS["P01"], "grants", {"C04": ("D24",)})
    assert security.security_checks(str(SCRIPT))[0][0] is False
