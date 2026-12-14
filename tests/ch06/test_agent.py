"""Checks for Chapter 6.

The first group runs anywhere, with scripted decisions and the stand-in
database. LangGraph itself is real. The second group needs Neo4j with the
embeddings loaded.
"""
import json
from functools import partial
from pathlib import Path

import pytest

import fake_agent
import fake_graph
from meridian import agent, answers, evaluation, memory, text_to_cypher, tools
from meridian.llm import ModelError
from meridian.routing import retrieve_routed

ROLE = "RL02"
SCRIPT = Path(__file__).parent / "scripted.json"
ASK = {q["id"]: q["question"]
       for q in json.loads(evaluation.QUESTIONS.read_text("utf-8"))}
OWNER = "Who owns the Identity Service?"
NEEDS = "Which services does the Order Service need?"
plan = agent.scripted_planner(SCRIPT)
write = answers.scripted(SCRIPT)
routed = partial(retrieve_routed, write=text_to_cypher.scripted(SCRIPT))


def run(question, role=ROLE, planner=plan):
    return agent.investigate(ASK.get(question, question), role, planner,
                             write, routed)


# ---------- Section 6.3: the tools ----------

def test_each_tool_returns_evidence_with_sources(fake):
    facts = tools.call("lookup", ["S11"], ROLE)
    assert facts.status == "ok" and len(facts.results) == 11
    assert "D16-DESCRIBES-S11" in [r.result_id for r in facts.results]
    chain = tools.call("path", ["S12", "S09"], ROLE)
    assert [r.result_id for r in chain.results] == [
        "S12-DEPENDS_ON-S11", "S11-DEPENDS_ON-S04", "S04-DEPENDS_ON-S08",
        "S08-DEPENDS_ON-S09"]
    assert len(tools.call("reach", ["S09"], ROLE).results) == 6
    found = tools.call("search", ["Who approves a production restart?"], ROLE)
    assert [r.result_id for r in found.results][:2] == ["D09-C001", "D08-C001"]
    pages = tools.call("read", ["D16"], ROLE)
    assert [r.result_id for r in pages.results] == [
        "D16-C001", "D16-C002", "D16-C003"]
    assert pages.results[2].evidence_ids == ("D16",)
    assert "the Order Service failed" in pages.results[2].content


def test_an_empty_result_is_not_an_error_for_a_search_tool(fake):
    nothing = tools.call("path", ["S05", "S09"], ROLE)
    assert nothing.status == "ok" and nothing.results == ()


@pytest.mark.parametrize("name, arguments, role, status", [
    ("restart", ["S09"], ROLE, "UNKNOWN_TOOL"),
    ("lookup", ["S11", "S12"], ROLE, "INVALID_ARGUMENT"),
    ("lookup", ["S11", "RL01"], ROLE, "INVALID_ARGUMENT"),
    ("lookup", ["Inventory API"], ROLE, "INVALID_ARGUMENT"),
    ("read", ["S11"], ROLE, "INVALID_ARGUMENT"),
    ("path", ["S12"], ROLE, "INVALID_ARGUMENT"),
    ("search", ["ab"], ROLE, "INVALID_ARGUMENT"),
    ("read", [16], ROLE, "INVALID_ARGUMENT"),
    ("lookup", ["S99"], ROLE, "NOT_FOUND"),
    ("read", ["D12"], ROLE, "NOT_FOUND"),          # Restricted
    ("read", ["D99"], ROLE, "NOT_FOUND"),          # does not exist
    ("lookup", ["S11"], "RL03", "NOT_FOUND"),      # Internal, role is Public
])
def test_each_refusal_has_its_own_code(fake, name, arguments, role, status):
    outcome = tools.call(name, arguments, role)
    assert outcome.status == status and outcome.results == ()
    assert outcome.message


def test_a_forbidden_document_looks_the_same_as_a_missing_one(fake):
    hidden = tools.call("read", ["D12"], ROLE)
    absent = tools.call("read", ["D99"], ROLE)
    assert hidden == absent
    assert tools.call("read", ["D12"], "RL01").status == "NOT_FOUND"


def test_a_database_failure_is_reported_and_never_raised(fake, monkeypatch):
    from neo4j.exceptions import ServiceUnavailable

    def down(*args):
        raise ServiceUnavailable("no route")

    monkeypatch.setitem(tools.TOOLS, "reach", tools.Tool(
        "x", {"service": tools.SERVICE}, down))
    outcome = tools.call("reach", ["S09"], ROLE)
    assert outcome.status == "UNAVAILABLE" and "ServiceUnavailable" in (
        outcome.message)


def test_the_catalog_tells_the_model_when_to_use_each_tool():
    listed = tools.catalog()
    assert listed.count("\n") == 4 and "- read(document): " in listed
    assert "- path(from_service, to_service): " in listed
    for tool in tools.TOOLS.values():
        assert "Use it" in tool.description


# ---------- Sections 6.1, 6.2 and 6.4: the loop ----------

def test_the_agent_finds_the_document_the_pipeline_could_not(fake):
    before = answers.answer_question(ASK["Q19"], ROLE, routed, write)
    assert "D16" not in [source for source, _ in before.sources]
    final = run("Q19")
    assert [(s["tool"], s["arguments"], s["status"], s["added"])
            for s in final["steps"]] == [
        ("lookup", ["S11"], "ok", 9), ("read", ["D16"], "ok", 3)]
    assert final["stop"] == "the planner chose to answer"
    answer = final["answer"]
    assert answer.status == "answered" and not answer.notes
    assert ("D16", "current") in answer.sources
    assert [c.kind for c in answer.claims].count("inferred") == 1
    assert "D16" in evaluation.evidence(final["results"])


def test_most_questions_need_no_step_at_all(fake):
    final = run("Q01")
    assert final["steps"] == []
    assert final["stop"] == "the planner chose to answer"
    assert final["answer"].status == "answered"


def test_a_bad_plan_is_contained_step_by_step(fake):
    final = run(OWNER)
    assert [(s["tool"], s["status"], s["added"]) for s in final["steps"]] == [
        ("restart", "UNKNOWN_TOOL", 0), ("lookup", "ok", 8),
        ("read", "NOT_FOUND", 0), ("lookup", "REPEATED", 0)]
    assert final["stop"] == "two steps in a row found nothing new"
    assert final["answer"].status == "answered"
    assert not any(r.classification == "Restricted"
                   for r in final["results"])


def test_the_step_limit_ends_a_plan_that_never_stops(fake):
    final = run(NEEDS)
    assert len(final["steps"]) == agent.MAX_STEPS == 6
    assert final["stop"] == "the step limit was reached"
    assert final["answer"].status == "answered"


def test_a_planner_that_fails_still_leaves_a_checked_answer(fake):
    def down(question, packet, steps):
        raise ModelError("openai: APIConnectionError")

    final = run("Q01", planner=down)
    assert final["stop"].startswith("the planner failed")
    assert final["answer"].status == "answered"
    odd = run("Q01", planner=lambda *_: {"tool": "lookup"})
    assert odd["stop"] == "the planner's reply was not a decision"
    assert odd["answer"].status == "answered"


def test_an_unclear_question_is_settled_before_any_decision(fake):
    def never(*args):
        raise AssertionError("no planner, no retrieval")

    final = agent.investigate("How do I recover the Inventory service?",
                              ROLE, never, never, never)
    assert final["stop"] == "the question is unclear"
    assert final["answer"].status == "clarify" and final["steps"] == []


def test_the_role_limits_the_agent_as_it_limits_the_pipeline(fake):
    final = run("Q19", role="RL03")
    assert [s["status"] for s in final["steps"]] == ["NOT_FOUND", "NOT_FOUND"]
    assert final["results"] == []
    assert final["answer"].status == "not_in_sources"


def test_the_planner_sees_the_tools_the_calls_and_the_evidence(
        fake, monkeypatch):
    sent = []
    monkeypatch.setattr(
        agent, "complete_json",
        lambda system, user, schema: sent.append((system, user, schema))
        or {"tool": "answer", "arguments": [], "reason": "enough"})
    final = agent.investigate(ASK["Q19"], ROLE, agent.ask_planner, write,
                              routed)
    (system, user, schema), = sent
    assert final["stop"] == "the planner chose to answer"
    assert "- lookup(id): Facts about one service" in system
    assert "at most 6 calls" in system and "{limit}" not in system
    assert user.startswith(f"Question: {ASK['Q19']}\n\nCalls made so far:\n"
                           "None yet.")
    assert "Documents named by the evidence and not read: D03, D15" in user
    assert "[E1] fact from SC04" in user
    assert schema["properties"]["tool"]["enum"] == [
        "lookup", "path", "reach", "search", "read", "answer"]


def test_the_agent_scoreboard_matches_the_book(fake, capsys, monkeypatch):
    agent.scoreboard(plan, write, routed)
    printed = capsys.readouterr().out.split("\n")
    assert printed[5].split() == ["Contradictory", "13", "13", "2"]
    assert printed[7].split() == ["Total", "60", "60", "2"]
    assert printed[9] == ("Planner calls: 26. "
                          "Questions that used a tool: 1 of 24.")


# ---------- Section 6.5: memory ----------

RUNBOOK = "Which runbook should I follow for an Inventory API outage?"
FOLLOW_UP = "What breaks if it goes down?"


def turn(store, question, session="s1", user="P02", role=ROLE):
    return memory.ask(store, session, user, question, role,
                      lambda q, r: run(q, r)["answer"])


def test_a_follow_up_is_understood_from_the_last_question(fake):
    store = memory.Memory()
    _, first = turn(store, ASK["Q01"])
    resolved, second = turn(store, FOLLOW_UP)
    assert first.status == second.status == "answered"
    assert resolved == "What breaks if the Inventory API goes down?"
    assert "Six services depend on S09" in second.claims[0].text
    session = store.sessions["s1"]
    assert session.focus == "S09" and session.turns == [
        (ASK["Q01"], "answered"), (resolved, "answered")]


def test_memory_keeps_no_evidence_and_no_answers(fake):
    store = memory.Memory()
    turn(store, ASK["Q01"])
    kept = store.sessions["s1"]
    assert set(vars(kept)) == {"user_id", "focus", "turns", "touched"}
    assert all(isinstance(item, str) for t in kept.turns for item in t)


def test_without_a_focus_the_assistant_asks(fake):
    def never(question, role):
        raise AssertionError("nothing may run")

    resolved, answer = memory.ask(memory.Memory(), "s1", "P02", FOLLOW_UP,
                                  ROLE, never)
    assert answer.status == "clarify"
    assert answer.missing == ('What does "it" refer to? Please name it.',)


def test_a_named_entity_always_wins_over_memory(fake):
    store = memory.Memory()
    turn(store, ASK["Q01"])
    session = store.sessions["s1"]
    assert store.resolve(session, "Who owns the Identity Service?") == (
        "Who owns the Identity Service?", "")
    assert store.resolve(session, "What is its purpose?") == (
        "What is the Inventory API's purpose?", "")


def test_sessions_are_private_and_expire(fake):
    now = [1000.0]
    store = memory.Memory(clock=lambda: now[0])
    mine = store.session("s1", "P02")
    mine.focus = "S09"
    assert store.session("s1", "P02").focus == "S09"
    assert store.session("s1", "P04").focus == ""      # another user
    mine = store.session("s2", "P02")
    mine.focus = "S03"
    now[0] += memory.MAX_AGE + 1
    assert store.session("s2", "P02").focus == ""      # expired


def test_memory_cannot_raise_what_a_role_may_read(fake):
    store = memory.Memory()
    turn(store, ASK["Q01"])
    _, answer = turn(store, FOLLOW_UP, role="RL03")
    assert answer.status == "not_in_sources" and answer.claims == ()


# ---------- Section 6.6: the approval gate ----------

def open_scripted(planner=plan, **options):
    return agent.open_agent(planner, write, routed, **options)


def test_a_proposal_pauses_the_run_until_a_person_rules(fake):
    app = open_scripted()
    paused = agent.begin(app, "r1", RUNBOOK, ROLE)
    assert paused["answer"] is None and paused["stop"] == ""
    assert agent.waiting(app, "r1") == {
        "action": "restart", "target": "S09",
        "reason": "D01 calls for a controlled restart of S09, "
                  "after approval."}
    final = agent.rule(app, "r1", False, "P03")
    assert final["proposal"]["approved"] is False
    assert final["proposal"]["ruled_by"] == "P03"
    assert final["stop"] == "a person ruled on a proposed action"
    assert final["answer"].status == "answered"
    assert agent.waiting(app, "r1") is None


def test_an_approval_is_recorded_and_carries_nothing_out(fake):
    app = open_scripted()
    agent.begin(app, "r1", RUNBOOK, ROLE)
    final = agent.rule(app, "r1", True, "P03")
    assert final["proposal"] == {
        "action": "restart", "target": "S09", "approved": True,
        "ruled_by": "P03",
        "reason": "D01 calls for a controlled restart of S09, "
                  "after approval."}
    assert [s["tool"] for s in final["steps"]] == ["read"]
    assert set(tools.TOOLS) == {"lookup", "path", "reach", "search", "read"}


def test_a_ruling_reaches_only_the_run_that_is_waiting(fake):
    app = open_scripted()
    agent.begin(app, "r1", RUNBOOK, ROLE)
    done = agent.begin(app, "r2", ASK["Q01"], ROLE)
    assert done["answer"].status == "answered"
    for run_id in ("r2", "never-started"):
        with pytest.raises(ValueError, match="not waiting"):
            agent.rule(app, run_id, True, "P03")
    assert agent.waiting(app, "r1")["target"] == "S09"
    agent.rule(app, "r1", True, "P03")
    with pytest.raises(ValueError, match="not waiting"):
        agent.rule(app, "r1", True, "P03")          # no second ruling


def test_only_a_plain_yes_from_a_person_counts_as_approval(fake):
    from langgraph.types import Command

    app = open_scripted()
    agent.begin(app, "r1", RUNBOOK, ROLE)
    config = {"configurable": {"thread_id": "r1"}}
    final = app.invoke(Command(resume={"approved": "yes", "by": "x"}), config)
    assert final["proposal"]["approved"] is False


@pytest.mark.parametrize("arguments", [
    ["delete", "S09"], ["restart", "D01"], ["restart"],
    ["restart", "S09", "now"], ["approve", "S09"],
])
def test_a_proposal_outside_the_list_is_refused_without_a_pause(
        fake, arguments):
    def planner(question, packet, steps):
        if not steps:
            return {"tool": "propose", "arguments": arguments, "reason": "x"}
        return {"tool": "answer", "arguments": [], "reason": "enough"}

    app = open_scripted(planner)
    final = agent.begin(app, "r1", ASK["Q01"], ROLE)
    assert agent.waiting(app, "r1") is None
    assert [(s["tool"], s["status"]) for s in final["steps"]] == [
        ("propose", "REFUSED")]
    assert final["proposal"] == {} and final["answer"].status == "answered"


def test_an_agent_built_without_actions_can_propose_nothing(fake):
    app = open_scripted(actions=())
    final = agent.begin(app, "r1", RUNBOOK, ROLE)
    assert [s["status"] for s in final["steps"]] == ["ok", "REFUSED"]
    assert final["proposal"] == {}


def test_the_planner_cannot_rule_on_its_own_proposal(fake):
    for name in ("approve", "rule", "restart"):
        assert tools.call(name, ["S09"], ROLE).status == "UNKNOWN_TOOL"
    plain = agent.build(plan, write, routed)        # the agent of 6.4
    final = plain.invoke(agent.blank(RUNBOOK, ROLE))
    assert [s["status"] for s in final["steps"]] == ["ok", "REFUSED"]


def test_the_proposing_planner_is_told_the_rule_and_the_actions(
        fake, monkeypatch):
    sent = []
    monkeypatch.setattr(
        agent, "complete_json",
        lambda system, user, schema: sent.append((system, schema))
        or {"tool": "answer", "arguments": [], "reason": "enough"})
    agent.investigate(ASK["Q01"], ROLE, agent.proposing_planner(), write,
                      routed)
    (system, schema), = sent
    assert "must be one of restart" in system and "{actions}" not in system
    assert schema["properties"]["tool"]["enum"][-1] == "propose"
    assert "propose" not in agent.SCHEMA["properties"]["tool"]["enum"]


def test_saved_runs_keep_their_evidence_through_a_pause(fake, recwarn):
    app = open_scripted()
    agent.begin(app, "r1", RUNBOOK, ROLE)
    final = agent.rule(app, "r1", True, "P03")
    assert {type(r).__name__ for r in final["results"]} == {"RetrievalResult"}
    assert "D01-C003" in [r.result_id for r in final["results"]]
    assert not [w for w in recwarn if "unregistered" in str(w.message)]


# ---------- Neo4j and the embedding model needed ----------

@pytest.mark.parametrize("document", ["D16", "D12", "D99"])
def test_database_reads_a_document_like_the_stand_in(live, document):
    expected = fake_agent.FakeAgentGraph().document(
        document, tools.ROLE_CLASSES[ROLE])
    found = tools.read(document, ROLE)
    assert [(r.result_id, r.content) for r in found] == [
        (row["id"], row["text"]) for row in expected]


def test_live_agent_takes_the_same_two_steps(live):
    final = run("Q19")
    assert [(s["tool"], s["status"], s["added"]) for s in final["steps"]] == [
        ("lookup", "ok", 9), ("read", "ok", 3)]
    assert final["answer"].status == "answered"
    assert fake_graph.rows([{"id": r.result_id} for r in final["results"]])
