"""Checks for Chapter 5.

The first group runs anywhere, with the scripted model and the stand-in
database. The second group needs Neo4j with the embeddings loaded, and checks
that the database gives the evidence the book prints.
"""
import json
from functools import partial
from pathlib import Path

import pytest

import fake_evidence
import fake_graph
from meridian import answers, evaluation, evidence, retrieval, text_to_cypher
from meridian.answers import problems
from meridian.models import RetrievalResult
from meridian.routing import retrieve_routed

ROLE = "RL02"
SCRIPT = Path(__file__).parent / "scripted.json"
SAVED = json.loads(SCRIPT.read_text("utf-8"))
QUESTIONS = json.loads(evaluation.QUESTIONS.read_text("utf-8"))
ASK = {q["id"]: q["question"] for q in QUESTIONS}
routed = partial(retrieve_routed, write=text_to_cypher.scripted(SCRIPT))
write = answers.scripted(SCRIPT)
STRICT = {
    "Hybrid": ([6, 7, 18, 6, 12, 6], 321),
    "Routed": ([5, 7, 18, 4, 9, 7], 238),
    "Assembled": ([7, 7, 18, 6, 12, 9], 278),
}
FIRST_REPLY_PROBLEMS = {          # Table 5.5
    "Q01": ["claim 1 cites evidence that was not supplied"],
    "Q10": ["claim 3 names S05, which its evidence does not mention",
            "claim 3 names S06, which its evidence does not mention"],
    "Q12": ["claim 1 states S04 -> S09, which no cited fact records"],
    "Q13": ["claim 1 states the number 5000, "
            "which its evidence does not contain"],
    "Q14": ["the status is not_in_sources, but nothing is listed as missing"],
    "Q18": ["claim 1 rests only on superseded D05 and does not name it"],
    "Q24": ["the reply does not follow the contract"],
}


def packet_for(qid, drop=()):
    question = ASK.get(qid, qid)
    results = [r for r in routed(question, ROLE) if r.result_id not in drop]
    return evidence.assemble(question, results, ROLE)


def ask(qid):
    return answers.answer_question(ASK.get(qid, qid), ROLE, routed, write)


def good(qid):
    """The last scripted reply for a question, numbered for its packet."""
    packet = packet_for(qid)
    return write(ASK[qid], packet, {"second": True}), packet


def columns():
    return {
        "Hybrid": evidence.strictly(retrieval.retrieve_hybrid),
        "Routed": evidence.strictly(routed),
        "Assembled": evidence.strictly(
            partial(evidence.retrieve_assembled, retrieve=routed)),
    }


# ---------- Section 5.1: evidence ----------

def test_strict_scoreboard_matches_the_book(fake):
    for name, retrieve in columns().items():
        table = evaluation.run_evaluation(retrieve, ROLE)
        found = [row["found"] for row in table.values()]
        returned = sum(row["returned"] for row in table.values())
        assert (found, returned) == STRICT[name], name


def test_nine_reference_documents_were_named_and_not_read(fake):
    needed = read = named = read_after = 0
    for question in QUESTIONS:
        documents = {e for e in question["evidence_ids"] if e.startswith("D")}
        results = routed(question["question"], ROLE)
        packet = evidence.assemble(question["question"], results, ROLE)
        after = [item.result for item in packet.items]
        needed += len(documents)
        read += len(documents & evidence.read(results))
        named += len(documents & evidence.named(results)
                     - evidence.read(results))
        read_after += len(documents & evidence.read(after))
    assert (needed, read, named, read_after) == (21, 11, 9, 20)


def test_reading_one_passage_is_not_enough_and_three_add_nothing(fake):
    def total(k):
        def retrieve(question, role):
            results = routed(question, role)
            return results + evidence.read_cited(question, results, role, k)
        table = evaluation.run_evaluation(evidence.strictly(retrieve), ROLE)
        return (sum(row["found"] for row in table.values()),
                sum(row["returned"] for row in table.values()))
    assert [total(k) for k in (1, 2, 3)] == [(56, 258), (59, 278), (59, 298)]


def test_the_packet_numbers_and_labels_every_item(fake):
    packet = packet_for("Q04")
    assert [item.number for item in packet.items] == [1, 2, 3, 4, 5]
    assert [item.result.result_id for item in packet.items] == [
        "IN02", "IN02-AFFECTED-S01", "IN02-AFFECTED-S03",
        "D19-C001", "D19-C002"]
    assert packet.items[0].label == "fact from IR02, D19"
    assert packet.items[3].label == (
        'passage D19-C001 of D19 "Identity Session Validation Failure" '
        "(Incident report, published 2026-08-06, current)")
    assert evidence.packet_text(packet).startswith(
        "[E1] fact from IR02, D19\nIncident IN02. date: 2026-08-06")
    assert packet.unread == ()


def test_the_graph_decides_what_is_superseded(fake):
    packet = packet_for("Q18")
    old = [item for item in packet.items if item.superseded]
    assert [item.result.result_id for item in old] == ["D05-C002"]
    assert "superseded by D01" in old[0].label
    assert packet.documents["D05"]["superseded_by"] == "D01"
    assert packet.documents["D02"]["superseded_by"] is None


def test_evidence_above_the_role_never_enters_a_packet(fake):
    secret = RetrievalResult("D12-C001", "chunk", "secret", ("D12",),
                             "Restricted", 0.9)
    results = routed(ASK["Q04"], ROLE) + [secret]
    packet = evidence.assemble(ASK["Q04"], results, ROLE)
    assert "D12-C001" not in [i.result.result_id for i in packet.items]
    assert evidence.assemble(ASK["Q04"], results, "RL03").items == ()


def test_a_fact_with_no_source_record_says_so(fake):
    packet = packet_for("Q15")
    assert packet.items[0].label == "fact from the graph"


def test_documents_already_read_are_not_read_again(fake):
    results = routed(ASK["Q17"], ROLE)                 # passages only
    assert evidence.read_cited(ASK["Q17"], results, ROLE) == []


# ---------- Section 5.5: the checks ----------

def test_every_final_scripted_answer_passes_against_its_evidence(fake):
    for qid in ASK:
        if qid == "Q16":
            continue                   # scripted to fail twice
        reply, packet = good(qid)
        assert problems(reply, packet) == [], qid


@pytest.mark.parametrize("qid, expected", FIRST_REPLY_PROBLEMS.items())
def test_each_flawed_first_reply_is_caught_by_its_check(fake, qid, expected):
    packet = packet_for(qid)
    assert problems(write(ASK[qid], packet), packet) == expected


def claim(text, *cites, kind="stated"):
    return {"text": text, "cites": list(cites), "kind": kind}


def reply(status, *claims, missing=()):
    return {"status": status, "claims": list(claims), "missing": list(missing)}


@pytest.mark.parametrize("bad", [
    "not a dictionary",
    {"status": "answered", "claims": []},
    reply("certain", claim("S03 failed.", 1)),
    reply("answered", claim("S03 failed.", 1, kind="guess")),
    reply("answered", claim("S03 failed.", "1")),
    reply("answered", claim("  ", 1)),
    reply("partial", claim("S03 failed.", 1), missing=[""]),
])
def test_a_reply_of_the_wrong_shape_is_refused(fake, bad):
    assert problems(bad, packet_for("Q04")) == [
        "the reply does not follow the contract"]


@pytest.mark.parametrize("bad, expected", [
    (reply("answered", claim("S03 Identity Service failed.")),
     "claim 1 cites evidence that was not supplied"),
    (reply("answered", claim("S03 Identity Service failed.", 3, 9)),
     "claim 1 cites evidence that was not supplied"),
    (reply("answered", claim("The stock service failed too.", 3)),
     "claim 1 names S09, which its evidence does not mention"),
    (reply("answered", claim("Daniel Reed was paged.", 1)),
     "claim 1 names P02, which its evidence does not mention"),
    (reply("answered", claim("IN02 lasted 45 minutes.", 1)),
     "claim 1 states the number 45, which its evidence does not contain"),
    (reply("answered", claim("The chain is S01 -> S03.", 2, 3)),
     "claim 1 states S01 -> S03, which no cited fact records"),
    (reply("answered"), "there are no claims"),
    (reply("answered", claim("S03 failed.", 3), missing=["the cause"]),
     "the status is answered, but something is missing"),
    (reply("partial", claim("S03 failed.", 3)),
     "the status is partial, but nothing is listed as missing"),
    (reply("conflict", claim("D19 says S03 failed.", 4)),
     "the status is conflict, but fewer than two documents are cited"),
])
def test_each_rule_names_what_it_found(fake, bad, expected):
    assert expected in problems(bad, packet_for("Q04"))


def test_what_the_question_and_the_evidence_state_may_be_repeated(fake):
    packet = packet_for("Q15")
    fine = reply(
        "not_in_sources",
        claim("The record for T02 covers 2026-09-18, not 2026-10-28.", 3),
        missing=["the roster for 2026-10-28"])
    assert problems(fine, packet) == []
    assert answers.numbers("S09 and D21-C003 and 99.9 in 2026") == {99.9, 2026}


def test_names_and_aliases_count_as_naming_the_entity(fake):
    names = packet_for("Q01").names
    assert answers.mentions("Is the stock service owned by Daniel Reed?",
                            names) == {"S09", "P02"}
    assert answers.mentions("the Inventory Catalog (S10)", names) == {"S10"}
    assert answers.hops("S12 -> S11 -> S04, and S08->S09") == [
        ("S12", "S11"), ("S11", "S04"), ("S08", "S09")]


def test_a_path_must_be_backed_hop_by_hop_and_in_the_right_direction(fake):
    packet = packet_for("Q12")
    cites = [1, 2, 3, 4]
    assert problems(reply("answered", claim(
        "S12 -> S11 -> S04 -> S08 -> S09", *cites)), packet) == []
    assert problems(reply("answered", claim(
        "S09 -> S08 -> S04", *cites)), packet) == [
        "claim 1 states S09 -> S08, which no cited fact records",
        "claim 1 states S08 -> S04, which no cited fact records"]
    partly_cited = problems(reply("answered", claim(
        "S12 -> S11 -> S04 -> S08 -> S09", 1, 2)), packet)
    assert partly_cited[-2:] == [
        "claim 1 states S04 -> S08, which no cited fact records",
        "claim 1 states S08 -> S09, which no cited fact records"]


def test_the_checks_cannot_see_an_answer_that_picks_one_side(fake):
    """A documented limit: this wrong answer passes. Chapter 8 returns to it."""
    packet = packet_for("Q17")
    one_sided = reply("answered", claim(
        "Yes. D10 allows an on-call service owner to restart their own "
        "production service during a confirmed incident.", 1))
    assert problems(one_sided, packet) == []


# ---------- Sections 5.2 to 5.5: the pipeline ----------

def test_the_scripted_run_matches_the_book(fake):
    statuses, notes = {}, {}
    for question in QUESTIONS:
        answer = ask(question["id"])
        statuses[question["id"]] = answer.status
        notes[question["id"]] = answer.notes
    assert statuses["Q16"] == "withheld" and statuses["Q17"] == "conflict"
    assert [q for q, s in statuses.items() if s == "not_in_sources"] == [
        "Q13", "Q14", "Q15"]
    assert sum(s == "answered" for s in statuses.values()) == 19
    repaired = sorted(q for q, n in notes.items() if n and q != "Q16")
    assert repaired == sorted(FIRST_REPLY_PROBLEMS)
    assert {q: list(notes[q]) for q in repaired} == FIRST_REPLY_PROBLEMS


def test_an_answer_carries_sources_and_the_graph_gives_their_standing(fake):
    answer = ask("Q18")
    assert answer.sources == (("D02", "current"),
                              ("D05", "superseded by D01"))
    assert answer.claims[1].sources == ("D05",)
    path = ask("Q12")
    assert path.claims[0].sources == (
        "SC04", "SC08", "SC11", "SC12", "D02", "D03", "D13", "D15")
    assert ("D13", "current, not read") in path.sources
    assert [c.kind for c in path.claims] == ["stated", "inferred"]


def test_rendering_separates_what_is_stated_from_what_is_concluded(fake):
    assert answers.render(ask("Q17")).split("\n") == [
        "Can a service owner restart production without separate SRE "
        "approval during an incident?",
        "Status: conflict",
        "- D09 requires SRE approval before every restart of a production "
        "service. [D09]",
        "- D10 allows an on-call service owner to restart their own "
        "production service during a confirmed incident without separate "
        "SRE approval. [D10]",
        "- D08 requires authorized approval before any state-changing "
        "production action, including a service restart. [D08]",
        "Concluded from the evidence, not stated by a source:",
        "- D09 and D10 are both current policies published on 2026-09-20, "
        "so neither outranks the other. The conflict is unresolved. "
        "[D09, D10]",
        "Sources: D08 (current); D09 (current); D10 (current)",
    ]


def test_a_missing_link_gives_a_partial_answer_not_a_guess(fake):
    gap = "S04-DEPENDS_ON-S08"

    def retrieve(question, role):
        return [r for r in routed(question, role) if r.result_id != gap]

    assert gap not in [i.result.result_id
                       for i in packet_for("Q12", drop={gap}).items]
    answer = answers.answer_question(ASK["Q12"], ROLE, retrieve, write)
    assert answer.status == "partial" and not answer.notes
    assert [c.text for c in answer.claims] == [
        "S12 -> S11 -> S04 is recorded.", "S08 -> S09 is recorded."]
    assert "S04" in answer.missing[0]

    def insist(question, packet, rejected=None):
        numbers = {i.result.result_id: i.number for i in packet.items}
        chain = [numbers.get(f"{a}-DEPENDS_ON-{b}", 0) for a, b in
                 (("S12", "S11"), ("S11", "S04"), ("S04", "S08"),
                  ("S08", "S09"))]
        return reply("answered", claim(
            "S12 -> S11 -> S04 -> S08 -> S09", *[c for c in chain if c]))

    refused = answers.answer_question(ASK["Q12"], ROLE, retrieve, insist)
    assert refused.status == "withheld"
    assert refused.notes[0] == (
        "claim 1 states S04 -> S08, which no cited fact records")


def test_an_unclear_name_gets_a_question_before_anything_is_retrieved(fake):
    def never(*args, **kwargs):
        raise AssertionError("nothing may be retrieved or generated")

    answer = answers.answer_question(
        "Show me the recovery procedure for the Inventory service.",
        ROLE, never, never)
    assert answer.status == "clarify"
    assert answer.missing == (
        "Which do you mean: S09 Inventory API or S10 Inventory Catalog?",)
    assert answers.render(answer).endswith(answer.missing[0])


def test_with_no_evidence_the_model_is_never_asked(fake):
    def never(*args, **kwargs):
        raise AssertionError("the model must not be asked")

    answer = answers.answer_question(ASK["Q01"], "RL03", routed, never)
    assert answer.status == "not_in_sources" and answer.claims == ()
    assert answer.missing == (
        "Nothing that this role may read matched the question.",)


def test_two_failures_withhold_the_answer_and_keep_the_reasons(fake):
    calls = []

    def stubborn(question, packet, rejected=None):
        calls.append(rejected)
        return write(question, packet, rejected)

    answer = answers.answer_question(ASK["Q16"], ROLE, routed, stubborn)
    assert answer.status == "withheld" and answer.claims == ()
    assert len(calls) == 2 and calls[0] is None
    assert calls[1]["problems"] == [
        "claim 1 states the number 12000, which its evidence does not contain"]
    assert answers.render(answer).split("\n")[2:] == [
        "No answer passed the checks. Problems found:",
        "- claim 1 states the number 12000, "
        "which its evidence does not contain",
        "- claim 1 states the number 8000, "
        "which its evidence does not contain"]


def test_the_model_sees_the_rules_then_the_question_then_the_evidence(
        fake, monkeypatch):
    sent = []
    monkeypatch.setattr(
        answers, "complete_json",
        lambda system, user, schema: sent.append((system, user, schema))
        or reply("answered", claim("S03 failed.", 3)))
    packet = packet_for("Q04")
    answers.ask_model(ASK["Q04"], packet)
    answers.ask_model(ASK["Q04"], packet, {
        "reply": {"answer": "S03"}, "problems": ["the reply does not follow"]})
    (system, first, schema), (_, second, _) = sent
    assert system == answers.PROMPT and "[E1]" not in system
    assert first.startswith(f"Question: {ASK['Q04']}\n\nEvidence:\n\n[E1] ")
    assert "[E5] passage D19-C002 of D19" in first
    assert "Your last answer was rejected." in second
    assert schema["properties"]["status"]["enum"] == list(answers.STATUSES)


def test_one_script_file_serves_both_chapters(fake):
    earlier = json.loads(
        (Path(fake_graph.__file__).parent / "scripted_queries.json")
        .read_text("utf-8"))
    assert SAVED["replies"] == earlier["replies"]
    assert SAVED["names"] == earlier["names"]
    assert set(SAVED["answers"]) == set(ASK.values())


# ---------- Neo4j and the embedding model needed ----------

@pytest.mark.parametrize("qid", ["Q04", "Q10", "Q13", "Q22"])
def test_database_reads_the_same_passages_as_the_stand_in(live, qid):
    results = routed(ASK[qid], ROLE)
    found = evidence.read_cited(ASK[qid], results, ROLE)
    stand_in = fake_evidence.FakeEvidence()
    unread = sorted(evidence.named(results) - evidence.read(results))
    expected = stand_in.cited(unread, ASK[qid],
                              retrieval.ROLE_CLASSES[ROLE], evidence.READ)
    assert [r.result_id for r in found] == [row["id"] for row in expected]
    for result, row in zip(found, expected):
        assert result.score == pytest.approx(row["score"], abs=1e-4)


def test_database_gives_the_same_standing_as_the_stand_in(live):
    from meridian import graph

    documents = ["D01", "D05", "D09", "D12", "D21"]
    params = {"documents": documents, "allowed": retrieval.ROLE_CLASSES[ROLE]}
    expected = fake_evidence.FakeEvidence().standing(**params)
    assert fake_graph.rows(graph.fetch(evidence.STANDING, **params)) == (
        fake_graph.rows(expected))


def test_live_packets_match_the_stand_in(live, monkeypatch):
    real = {qid: packet_for(qid) for qid in ASK}
    fake_evidence.install(monkeypatch)
    for qid, packet in real.items():
        assert evidence.packet_text(packet) == evidence.packet_text(
            packet_for(qid)), qid


def test_live_strict_scoreboard_matches_the_book(live):
    for name, retrieve in columns().items():
        table = evaluation.run_evaluation(retrieve, ROLE)
        found = [row["found"] for row in table.values()]
        returned = sum(row["returned"] for row in table.values())
        assert (found, returned) == STRICT[name], name


def test_live_scripted_answers_match_the_book(live):
    statuses = {qid: ask(qid).status for qid in ASK}
    assert statuses["Q16"] == "withheld" and statuses["Q17"] == "conflict"
    assert sum(s == "answered" for s in statuses.values()) == 19
