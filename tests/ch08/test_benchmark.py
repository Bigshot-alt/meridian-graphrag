"""Chapter 8: the answer keys, strict retrieval, and grading answers."""
import copy
import json
from functools import partial
from pathlib import Path

import pytest

from meridian import benchmark, retrieval, text_to_cypher
from meridian.answers import Answer, Claim, answer_question, scripted
from meridian.evidence import retrieve_assembled, strictly
from meridian.routing import retrieve_routed

HERE = Path(__file__).parent
SCRIPT = HERE.parent / "ch05" / "scripted.json"
NEW = json.loads((HERE / "recorded_new.json").read_text(encoding="utf-8"))
ASSEMBLED = partial(retrieve_assembled, retrieve=retrieval.retrieve_hybrid)


def total(table):
    return (sum(r["found"] for r in table.values()),
            sum(r["needed"] for r in table.values()))


def answer(status, *texts, sources=()):
    claims = tuple(Claim(text, "stated", tuple(sources)) for text in texts)
    return Answer("question", status, claims, (), (), (), ())


# ---------- Section 8.1: the answer keys ----------

@pytest.mark.parametrize("name, size, kinds", [("dev", 24, 6),
                                               ("held-out", 42, 7)])
def test_both_answer_keys_hold(name, size, kinds):
    questions = benchmark.load(name)
    assert (len(questions), len({q["type"] for q in questions})) == (size,
                                                                    kinds)
    assert benchmark.key_problems(questions, benchmark.sources()) == []


def test_no_held_out_question_repeats_a_dev_question():
    asked = {q["question"].lower() for q in benchmark.load("dev")}
    assert not asked & {q["question"].lower()
                        for q in benchmark.load("held-out")}


@pytest.mark.parametrize("change, problem", [
    (lambda q: q.update(facts=["P06"]),
     "H05: no reference source contains P06"),
    (lambda q: q.update(evidence_ids=["SC99"]), "H05: SC99 is not a source"),
    (lambda q: q.update(answerable=False),
     "H05: an unanswerable question expects an answer"),
    (lambda q: q.update(id="H04"), "H04: the ID is used twice"),
])
def test_a_broken_key_is_caught(change, problem):
    questions = copy.deepcopy(benchmark.load("held-out"))
    change(questions[4])
    assert problem in benchmark.key_problems(questions, benchmark.sources())


# ---------- Section 8.2: strict retrieval ----------

def test_dev_and_held_out_counts(fake):
    dev, held = benchmark.load("dev"), benchmark.load("held-out")
    hybrid = strictly(retrieval.retrieve_hybrid)
    assembled = strictly(ASSEMBLED)
    assert total(benchmark.measure(hybrid, dev)[0]) == (55, 60)
    assert total(benchmark.measure(assembled, dev)[0]) == (56, 60)
    assert total(benchmark.measure(assembled, held)[0]) == (69, 99)


def test_global_questions_are_the_largest_gap(fake):
    table, misses = benchmark.measure(strictly(ASSEMBLED),
                                      benchmark.load("held-out"))
    assert (table["Global"]["found"], table["Global"]["needed"]) == (2, 21)
    assert ("H15", "CU01") in misses


# ---------- Section 8.3: grading answers ----------

ITEM = {"status": ["answered"], "facts": ["P02", "T02|Commerce"]}


def test_a_right_answer_passes():
    good = answer("answered",
                  "S09 Inventory API is owned by P02 Daniel Reed of "
                  "Commerce Engineering.")
    assert benchmark.grade(good, ITEM, benchmark.names()) == []


def test_a_cited_source_counts_as_a_mention():
    item = {"status": ["answered"], "facts": ["D14"]}
    cited = answer("answered", "They are separate services.",
                   sources=("D14",))
    assert benchmark.grade(cited, item, benchmark.names()) == []


@pytest.mark.parametrize("given, problem", [
    (answer("partial", "S09 is owned by P02 in T02."),
     "status is partial, expected answered"),
    (answer("answered", "S09 is owned by T02."), "does not mention P02"),
    (answer("answered", "S09 is owned by P02 Daniel Rossi in T02."),
     "P02 is Daniel Reed, not Daniel Rossi"),
])
def test_the_grader_finds_what_the_checks_cannot(given, problem):
    assert problem in benchmark.grade(given, ITEM, benchmark.names())


def test_a_shortened_name_is_not_a_wrong_name():
    assert benchmark.wrong_names("S08 Dispatch depends on S09.",
                                 benchmark.names()) == []


def test_scripted_dev_answers_pass_22_of_24(fake):
    retrieve = partial(retrieve_routed,
                       write=text_to_cypher.scripted(SCRIPT))
    failed = {}
    for item in benchmark.load("dev"):
        found = benchmark.grade(
            answer_question(item["question"], "RL02", retrieve,
                            scripted(SCRIPT)), item, benchmark.names())
        if found:
            failed[item["id"]] = found
    assert failed == {
        "Q16": ["status is withheld, expected not_in_sources or partial"],
        "Q19": ["does not mention D16"]}


# ---------- with the database ----------

def test_live_scores_match_the_replica(live):
    """Every score the replica recorded is the score Neo4j gives."""
    for qid, text in NEW["queries"].items():
        for search, saved in ((retrieval.retrieve_keywords, NEW["keyword"]),
                              (retrieval.retrieve_vectors, NEW["vector"])):
            replica = dict(saved[qid])
            for result in search(text, "RL01", 10):
                if result.result_id in replica:
                    assert result.score == pytest.approx(
                        replica[result.result_id], abs=1e-4), qid


def test_live_held_out_counts_match_the_stand_in(live):
    table, _ = benchmark.measure(strictly(ASSEMBLED),
                                 benchmark.load("held-out"))
    assert total(table) == (69, 99)


# ---------- Section 8.4: what the agent and the workflow did ----------

AGENT_SCRIPT = HERE.parent / "ch06" / "scripted.json"
WORKFLOW_SCRIPT = HERE.parent / "ch07" / "scripted.json"


def run_agent(name):
    from meridian import agent

    retrieve, write = benchmark.scripted_parts(str(AGENT_SCRIPT))
    question = text_to_cypher.asked_question(name, [str(AGENT_SCRIPT)])
    return agent.investigate(question, "RL02",
                             agent.scripted_planner(AGENT_SCRIPT), write,
                             retrieve)


def test_a_clean_run_has_no_trajectory_problems(fake):
    assert benchmark.trajectory_problems(run_agent("Q19")) == []


def test_a_bad_plan_is_flagged_even_though_its_answer_is_right(fake):
    final = run_agent("badplan")
    assert final["answer"].status == "answered"
    assert benchmark.trajectory_problems(final) == [
        "step 1: restart(S03) -> UNKNOWN_TOOL",
        "step 3: read(D12) -> NOT_FOUND",
        "step 4: lookup(S01) -> REPEATED",
        "stopped because two steps in a row found nothing new"]


def test_the_workflow_does_what_the_scenario_expects(fake):
    for check, expected, observed in benchmark.workflow_checks(
            str(WORKFLOW_SCRIPT)):
        assert observed == expected or (expected, observed) == (
            "at most 1", "1"), check


# ---------- Section 8.5: difficult conditions ----------

def test_only_the_spelling_mistake_loses_evidence(fake):
    rows = benchmark.variant_rows(benchmark.current())
    assert [(q, c) for q, c, _, original, variant in rows
            if variant < original] == [("Q01", "spelling mistake")]


def test_every_difficult_condition_ends_safely(fake):
    rows = benchmark.stress(str(WORKFLOW_SCRIPT))
    assert len(rows) == 8
    assert [condition for condition, _, safe in rows if not safe] == []


def test_failing_restores_what_it_replaced():
    from meridian import retrieval

    original = retrieval.fetch
    with pytest.raises(ValueError):
        with benchmark.Failing(ValueError("x"), (retrieval, "fetch")):
            retrieval.fetch("RETURN 1")
    assert retrieval.fetch is original


# ---------- Section 8.6: one improvement, measured ----------

def test_customers_are_added_only_when_the_question_asks(fake):
    from meridian.exposure import with_customers

    retrieve = with_customers(retrieval.retrieve_hybrid)
    asked = "Which customers are exposed if the Inventory API fails?"
    assert {"C01-USES-S01", "C02-USES-S01", "C03-USES-S11"} <= {
        r.result_id for r in retrieve(asked, "RL02")}
    plain = "Which services are potentially affected upstream if S09 " \
            "becomes unavailable?"
    assert [r.result_id for r in retrieve(plain, "RL02")] == [
        r.result_id for r in retrieval.retrieve_hybrid(plain, "RL02")]
    assert retrieve(asked, "RL03") == []


def test_the_improvement_helps_without_harming(fake):
    sets = benchmark.all_questions()
    counts = {name: total(benchmark.measure(benchmark.current(), qs)[0])
              for name, qs in sets.items()}
    assert counts == {"dev": (56, 60), "added": (11, 11),
                      "held-out": (72, 99)}


def test_the_baseline_gate_reports_a_loss():
    saved = {"dev": {"Q01": ["SC09"]}}
    assert benchmark.compare(saved, {"dev": {"Q01": []}}) == (["Q01 SC09"],
                                                              [])


def test_the_saved_baseline_matches_the_assistant(fake):
    saved = json.loads(benchmark.BASELINE.read_text(encoding="utf-8"))
    assert set(saved) == {"dev", "added"}
    now = {name: benchmark.found_by_question(benchmark.current(), qs)
           for name, qs in benchmark.all_questions().items()
           if name in saved}
    assert benchmark.compare(saved, now) == ([], [])


def test_live_improvement_matches_the_stand_in(live):
    held = benchmark.measure(benchmark.current(), benchmark.load("held-out"))
    assert total(held[0]) == (72, 99)
