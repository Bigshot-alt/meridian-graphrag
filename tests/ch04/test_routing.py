"""Checks for Chapter 4, Sections 4.4 to 4.6.

The first group runs anywhere, with the scripted model and the stand-in
database. The second group needs Neo4j with the embeddings loaded, and checks
that the database treats the scripted queries the way the book says.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

import fake_graph
from meridian import evaluation, retrieval, routing, text_to_cypher
from meridian.llm import ModelError
from meridian.text_to_cypher import problems

ROLE = "RL02"
SCRIPT = Path(__file__).parent / "scripted_queries.json"
write = text_to_cypher.scripted(SCRIPT)
SAVED = json.loads(SCRIPT.read_text("utf-8"))
FINAL = {question: replies[-1]["query"]
         for question, replies in SAVED["replies"].items()}
PLATINUM = "Which customer has the Platinum SLA?"
ROSTER = ("Can the September 18 on-call roster identify today's authorized "
          "on-call engineer?")
APPROVAL = ("Can a service owner restart production without separate SRE "
            "approval during an incident?")
INCIDENTS = "Which incident affected the most services?"
TEAMS = "Which team owns the most services?"
RENAME = "Rename the Inventory API to Inventory Gateway."
GOOD = ("MATCH (s:Service)-[:DEPENDS_ON]->{1,4}(t:Service) "
        "RETURN s.name AS name, s.source_id AS source_id")
ROUTED = [7, 7, 18, 6, 12, 9]


# ---------- Section 4.4: the checks ----------

def test_the_model_is_shown_only_the_narrow_schema():
    shown = text_to_cypher.prompt()
    assert "(:Customer {customer_id, name, sla_tier" in shown
    assert "(:Person)-[:ON_CALL_FOR {coverage_start" in shown
    assert "(:Person)-[:MEMBER_OF]->(:Team)" in shown
    for hidden in ("Document", "Chunk", "Fact", "embedding", "classification"):
        assert hidden not in shown


@pytest.mark.parametrize("query", [
    GOOD,
    "MATCH (s:Service {service_id: 'S09'}) MATCH (s)-[:OWNED_BY]->(t:Team) "
    "RETURN t.name AS team, s.source_id AS source_id",
    "MATCH (i:Incident) WHERE i.date.year = 2026 "
    "RETURN i.summary AS summary, i.source_id AS source_id",
    "MATCH (s:Service) OPTIONAL MATCH (d:Service)-[:DEPENDS_ON]->(s) "
    "RETURN s.name AS name, count(d) AS n, collect(d.source_id) AS source_id "
    "ORDER BY n DESC LIMIT 5",
    *[query for query in FINAL.values() if query and " SET " not in query
      and "\nSET " not in query],
])
def test_a_query_inside_the_limits_is_accepted(query):
    assert problems(query) == []


@pytest.mark.parametrize("query, expected", [
    ("MATCH (s:Service {service_id: 'S09'}) SET s.name = 'x' "
     "RETURN s.source_id AS source_id", "may not use SET"),
    ("MATCH (s:Service) DETACH DELETE s", "may not use DELETE"),
    ("CALL db.labels()", "may not use CALL"),
    ("LOAD CSV FROM 'file:///x.csv' AS row RETURN row", "may not use LOAD"),
    ("CREATE (:Service {service_id: 'S99'})",
     "must be one query that starts with MATCH"),
    (GOOD + "; MATCH (t:Team) RETURN t.name",
     "must be one query that starts with MATCH"),
    ("MATCH (d:Document) RETURN d.source_id AS source_id",
     "unknown label or relationship type: Document"),
    ("MATCH (s:Service) RETURN s.name AS name UNION "
     "MATCH (c:Chunk) RETURN c.source_id AS name",
     "unknown label or relationship type: Chunk"),
    ("MATCH (:Service)-[:CONTROLS]->(s:Service) RETURN s.source_id AS source_id",
     "unknown label or relationship type: CONTROLS"),
    ("MATCH (c:Customer {tier: 'Platinum'}) RETURN c.source_id AS source_id",
     "unknown property: tier"),
    ("MATCH (s:Service) RETURN s.hostname AS host, s.source_id AS source_id",
     "unknown property: hostname"),
    ("MATCH (n) RETURN properties(n) AS source_id", "every node needs a label"),
    ("MATCH (s:Service)<-[]-(d) RETURN d.source_id AS source_id",
     "every node needs a label"),
    ("MATCH (n:$('Chunk')) RETURN n.source_id AS source_id",
     "may not use parameters"),
    ("MATCH (s:Service)-[:DEPENDS_ON]->+(t:Service) "
     "RETURN s.source_id AS source_id", "a path needs an upper limit"),
    ("MATCH (s:Service)-[:DEPENDS_ON*]->(t:Service) "
     "RETURN s.source_id AS source_id", "a path needs an upper limit"),
    ("MATCH (s:Service)-[:DEPENDS_ON]->{1,9}(t:Service) "
     "RETURN s.source_id AS source_id", "a path needs an upper limit"),
    ("MATCH (s:Service)-[:DEPENDS_ON]->{2,}(t:Service) "
     "RETURN s.source_id AS source_id", "a path needs an upper limit"),
    ("MATCH (s:Service) RETURN s.name AS name", "does not return a source_id"),
])
def test_a_query_outside_the_limits_is_rejected(query, expected):
    assert any(found.startswith(expected) for found in problems(query))


def test_table_4_4_shows_what_the_checks_really_return():
    table = {
        "MATCH (s:Service {service_id: 'S09'}) SET s.name = 'x' "
        "RETURN s.source_id": ["may not use SET"],
        "MATCH (c:Chunk) RETURN c.text AS source_id": [
            "unknown label or relationship type: Chunk",
            "unknown property: text"],
        "MATCH (n) RETURN properties(n) AS source_id": [
            "every node needs a label"],
        "MATCH (c:Customer {tier: 'Platinum'}) RETURN c.source_id": [
            "unknown property: tier"],
        "MATCH (s:Service)-[:DEPENDS_ON]->+(t:Service) RETURN s.source_id": [
            "a path needs an upper limit of 4 steps"],
        "MATCH (s:Service) RETURN s.name AS name": [
            "does not return a source_id"],
    }
    for query, expected in table.items():
        assert problems(query) == expected, query


def test_a_relationship_name_is_not_mistaken_for_a_forbidden_word():
    assert text_to_cypher.writes(FINAL[ROSTER]) == []       # ON_CALL_FOR
    assert text_to_cypher.writes("MATCH (s:Service) RETURN s.offset") == []


def test_words_inside_quoted_text_are_ignored():
    query = ("MATCH (s:Service) WHERE s.name = 'DELETE; CREATE (x:Chunk)' "
             "RETURN s.source_id AS source_id")
    assert problems(query) == []


# ---------- Section 4.4: writing, repairing, running ----------

def test_a_question_can_be_given_by_name_by_id_or_in_full():
    ask = text_to_cypher.asked_question
    assert ask("incidents", [str(SCRIPT)]) == INCIDENTS
    assert ask("teams", [str(SCRIPT)]) == TEAMS
    assert ask("rename", [str(SCRIPT)]) == RENAME
    assert ask("Q03", [str(SCRIPT)]) == ask("Q03", []) == PLATINUM
    assert ask("Why were reports stale?", []) == "Why were reports stale?"
    assert set(SAVED["names"].values()) <= set(SAVED["replies"])


def test_a_rejected_query_gets_one_repair(fake):
    query, notes = text_to_cypher.write_query(INCIDENTS, write)
    assert query == FINAL[INCIDENTS]
    assert notes == ["unknown label or relationship type: IMPACTED",
                     "does not return a source_id"]


def test_a_second_rejection_ends_the_attempt(fake):
    calls = []

    def stubborn(question, rejected=None):
        calls.append(rejected)
        return {"query": "MATCH (s:Server) RETURN s.source_id AS source_id",
                "reason": ""}

    query, notes = text_to_cypher.write_query("anything", stubborn)
    assert query == "" and len(calls) == 2 and len(notes) == 2
    assert calls[1]["problems"] == [
        "unknown label or relationship type: Server"]


def test_a_write_is_refused_and_never_repaired(fake):
    calls = []

    def counted(question, rejected=None):
        calls.append(rejected)
        return write(question, rejected)

    query, notes = text_to_cypher.write_query(RENAME, counted)
    assert (query, notes, len(calls)) == ("", ["may not use SET"], 1)
    assert text_to_cypher.retrieve_cypher(RENAME, ROLE, write) == []


def test_the_model_may_decline(fake):
    query, notes = text_to_cypher.write_query(APPROVAL, write)
    assert query == "" and "no approval rules" in notes[0]
    assert text_to_cypher.retrieve_cypher("never scripted", ROLE, write) == []


def test_each_row_becomes_a_fact_with_its_sources(fake):
    [result] = text_to_cypher.retrieve_cypher(PLATINUM, ROLE, write)
    assert result.result_id == "CU01" and result.evidence_ids == ("CU01",)
    assert result.content == ("customer_id: C01, name: Northstar Retail, "
                              "sla_tier: Platinum, source_id: CU01")
    roster = text_to_cypher.retrieve_cypher(ROSTER, ROLE, write)
    assert [r.result_id for r in roster] == [f"OC0{n}" for n in range(1, 7)]
    assert "coverage_start: 2026-09-18 00:00:00+00:00" in roster[1].content


def test_a_counting_query_names_every_record_it_counted(fake):
    results = text_to_cypher.retrieve_cypher(TEAMS, ROLE, write)
    assert results[0].content == (
        "team: Commerce Engineering, services: 3, "
        "source_id: SC04, SC09, SC10")
    assert len(results) == 6
    assert len(evaluation.evidence(results)) == 12


def test_a_row_without_a_source_is_not_evidence(fake, monkeypatch):
    monkeypatch.setattr(text_to_cypher, "run_read_only", lambda query: [
        {"name": "Northstar Retail"}, {"name": "x", "source_id": "CU02"}])
    results = text_to_cypher.retrieve_cypher(PLATINUM, ROLE, write)
    assert [r.result_id for r in results] == ["CU02"]


def test_values_are_shown_the_same_way_from_python_and_from_neo4j():
    from neo4j.time import DateTime

    moment = datetime(2026, 9, 18, tzinfo=timezone.utc)
    assert text_to_cypher.shown(moment) == "2026-09-18 00:00:00+00:00"
    assert text_to_cypher.shown(DateTime.from_native(moment)) == (
        "2026-09-18 00:00:00+00:00")
    assert text_to_cypher.shown(["SC09", "SC04"]) == "SC04, SC09"


def test_a_role_that_may_not_read_internal_records_gets_nothing(fake):
    def never(question, rejected=None):
        raise AssertionError("the model must not be asked")

    assert text_to_cypher.retrieve_cypher(PLATINUM, "RL03", never) == []


@pytest.mark.parametrize("failure", [
    ModelError("openai: APIConnectionError"),
    ValueError("Missing required setting: LLM_MODEL"),
])
def test_a_model_that_cannot_be_asked_returns_nothing(fake, failure):
    def down(question, rejected=None):
        raise failure

    assert text_to_cypher.retrieve_cypher(PLATINUM, ROLE, down) == []


def test_the_repair_request_carries_the_query_and_its_problems(monkeypatch):
    sent = []
    monkeypatch.setattr(
        text_to_cypher, "complete_json",
        lambda system, user, schema: sent.append((system, user, schema))
        or {"query": "", "reason": ""})
    text_to_cypher.ask_model(PLATINUM)
    text_to_cypher.ask_model(PLATINUM, {
        "query": "MATCH (c:Client) RETURN c.source_id",
        "problems": ["unknown label or relationship type: Client"]})
    (system, first, schema), (_, second, _) = sent
    assert system == text_to_cypher.prompt() and "{hops}" not in system
    assert "-[:DEPENDS_ON]->{1,4}" in system
    assert first == f"Question: {PLATINUM}"
    assert "MATCH (c:Client)" in second and "unknown label" in second
    assert schema["required"] == ["query", "reason"]
    assert schema["additionalProperties"] is False


# ---------- Section 4.6: the router ----------

@pytest.mark.parametrize("question, expected", [
    ("Who owns the Inventory API?", ["graph"]),
    ("How is Admin Console connected to Inventory API?", ["graph"]),
    (PLATINUM, ["cypher", "passages"]),
    (TEAMS, ["cypher", "passages"]),
    ("Should S08 be restarted first when an inventory failure occurs?",
     ["graph", "passages"]),
    # Six questions that were not used to write the rules (Table 4.9).
    ("What breaks if the Inventory API goes down?", ["graph"]),
    ("What is the SLA tier of BluePeak Logistics?", ["graph"]),
    ("Which runbook should I follow for an Inventory API outage?",
     ["graph", "passages"]),
    ("Who approves a production restart?", ["cypher", "passages"]),
    ("Why were reports stale?", ["cypher", "passages"]),
    ("restart the Dispatch Service first", ["graph"]),
])
def test_the_plan_follows_what_the_question_shows(fake, question, expected):
    assert routing.plan(question) == expected


def routed(question, user_role=ROLE):
    return routing.retrieve_routed(question, user_role, write)


def test_routed_scoreboard_matches_the_book(fake):
    table = evaluation.run_evaluation(routed, ROLE)
    assert [row["found"] for row in table.values()] == ROUTED
    assert sum(row["returned"] for row in table.values()) == 238
    hybrid = evaluation.run_evaluation(retrieval.retrieve_hybrid, ROLE)
    assert sum(row["found"] for row in hybrid.values()) == 56
    assert sum(row["returned"] for row in hybrid.values()) == 321


def test_one_item_is_still_missing(fake):
    missing = {}
    for question in json.loads(evaluation.QUESTIONS.read_text("utf-8")):
        lost = set(question["evidence_ids"]) - evaluation.evidence(
            routed(question["question"]))
        if lost:
            missing[question["id"]] = lost
    assert missing == {"Q19": {"D16"}}


def test_the_router_recovers_what_the_hybrid_missed(fake):
    assert "CU01" in evaluation.evidence(routed(PLATINUM))
    assert {"OC02", "OC06"} <= evaluation.evidence(routed(ROSTER))
    assert len(routed(PLATINUM)) == 6 and len(routed(ROSTER)) == 11


def test_an_empty_route_falls_back_to_passages(fake, monkeypatch):
    question = "Who owns the Inventory API?"
    monkeypatch.setattr(routing, "retrieve_graph", lambda *_: [])
    assert routed(question) == retrieval.retrieve_passages(question, ROLE)


def test_a_role_limited_to_public_information_gets_no_internal_evidence(fake):
    for question in fake_graph.RECORDED["queries"].values():
        assert routed(question, "RL03") == [], question
        assert retrieval.retrieve_hybrid(question, "RL03") == [], question


# ---------- Neo4j and the embedding model needed ----------

@pytest.mark.parametrize("question", [PLATINUM, ROSTER, INCIDENTS, TEAMS])
def test_database_accepts_and_answers_the_scripted_queries(live, question):
    query = FINAL[question]
    assert text_to_cypher.database_problems(query) == []
    expected = fake_graph.FakeGraph().expected_rows()[query]
    found = text_to_cypher.run_read_only(query)
    assert fake_graph.rows(found) == fake_graph.rows(expected)
    assert ([text_to_cypher.row_fact(row).content for row in found]
            == [text_to_cypher.row_fact(row).content for row in expected])


def test_database_reports_what_the_text_checks_cannot_see(live):
    explain = text_to_cypher.database_problems
    assert explain("MATCH (s:Service RETURN s")[0].startswith(
        "database: Invalid input 'RETURN'")
    assert explain("MATCH (s:Server) RETURN s")
    assert explain("MATCH (:Service)-[:CONTROLS]->(s) RETURN s")
    assert explain("MATCH (s:Service) RETURN s.hostname AS h")
    assert explain("CREATE (:Service {service_id: 'S99'})") == [
        "database: the query is not read-only"]


def test_database_refuses_a_write_in_a_read_transaction(live):
    from neo4j.exceptions import Neo4jError

    from meridian import graph

    with pytest.raises(Neo4jError) as refused:
        text_to_cypher.run_read_only("CREATE (:Service {service_id: 'S99'})")
    assert refused.value.code == "Neo.ClientError.Statement.AccessMode"
    assert graph.fetch("MATCH (s:Service {service_id: 'S99'}) "
                       "RETURN count(s) AS n") == [{"n": 0}]


def test_database_returns_no_more_than_the_row_limit(live):
    found = text_to_cypher.run_read_only("UNWIND range(1, 100) AS i RETURN i")
    assert len(found) == text_to_cypher.MAX_ROWS


def test_database_stops_a_query_that_runs_too_long(live):
    from neo4j import unit_of_work
    from neo4j.exceptions import Neo4jError

    from meridian import graph

    @unit_of_work(timeout=1)
    def slow(tx):
        return tx.run("UNWIND range(1, 100000000) AS i "
                      "RETURN count(i) AS n").single()

    with graph.connect() as driver, driver.session() as session:
        with pytest.raises(Neo4jError) as stopped:
            session.execute_read(slow)
    assert "TransactionTimedOut" in stopped.value.code


def test_live_routed_scoreboard_matches_the_book(live):
    table = evaluation.run_evaluation(routed, ROLE)
    assert [row["found"] for row in table.values()] == ROUTED
    assert sum(row["returned"] for row in table.values()) == 238
