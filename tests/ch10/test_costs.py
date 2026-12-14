"""Chapter 10: what a question costs, and making it cheaper safely."""
import pytest

from meridian import (answers, benchmark, costs, graph, security,
                      text_to_cypher)
from meridian.evidence import Packet

SCRIPT = "tests/ch09/scripted.json"
DEV = [item["question"] for item in benchmark.load("dev")]
READ = "MATCH (s:Service) RETURN s.service_id AS id"


class Trips:
    """A stand-in for one round trip to the database."""

    def __init__(self):
        self.made = []

    def __call__(self, query, parameters):
        self.made.append((query, parameters))
        return [{"id": "S01", "list": [1, 2]}]


@pytest.fixture
def trips(monkeypatch):
    made = Trips()
    monkeypatch.setattr(graph, "trip", made)
    yield made
    graph.keep_rows(0)


# ---------- Section 10.1: where a question spends ----------

def test_tokens_are_estimated_from_characters():
    assert [costs.tokens(n) for n in (0, 4, 5, 400)] == [0, 1, 2, 100]


def test_the_meter_sees_what_the_model_is_sent(monkeypatch):
    sent = []
    monkeypatch.setattr(answers, "complete_json",
                        lambda system, user, schema: sent.append(user) or {})
    monkeypatch.setattr(text_to_cypher, "complete_json",
                        lambda system, user, schema: sent.append(user) or {})
    packet = Packet("Who owns S09?", (), {}, (), {})
    rejected = {"reply": {"a": 1}, "problems": ["one", "two"]}
    answers.ask_model("Who owns S09?", packet, rejected)
    text_to_cypher.ask_model("Who owns S09?", {"query": "Q",
                                               "problems": ["three"]})
    assert sent == [answers.request("Who owns S09?", packet, rejected),
                    text_to_cypher.request("Who owns S09?", {
                        "query": "Q", "problems": ["three"]})]


def test_the_printed_profile(fake):
    meter = costs.profile(DEV, SCRIPT)
    assert [round(meter.average(name), 1) for _, name in costs.ROWS] == [
        8.8, 8.8, 1.1, 1.5, 11.5, 231.7, 1337.4, 114.0]
    assert [meter.most(name) for _, name in costs.ROWS] == [
        11, 11, 2, 2, 22, 396, 2267, 372]
    assert meter.total("asked names") == 117
    assert meter.total("model calls repair") == 9


# ---------- Section 10.2: one driver, and rows worth keeping ----------

def test_one_driver_serves_every_query(monkeypatch):
    opened = []

    class Driver:
        def execute_query(self, query, parameters, database_):
            return [], None, None

        def close(self):
            pass

    monkeypatch.setattr(graph, "connect", lambda: opened.append(1) or Driver())
    monkeypatch.setitem(graph._keep, "driver", None)
    for _ in range(3):
        graph.fetch(READ)
    assert len(opened) == 1


def test_rows_are_not_kept_unless_asked(trips):
    graph.fetch(READ)
    graph.fetch(READ)
    assert len(trips.made) == 2


def test_kept_rows_save_the_second_trip(trips):
    graph.keep_rows(300)
    graph.fetch(READ)
    graph.fetch(READ)
    graph.fetch(READ, id="S02")
    assert len(trips.made) == 2


def test_a_change_drops_every_kept_row(trips):
    graph.keep_rows(300)
    graph.fetch(READ)
    graph.fetch("MATCH (s:Service {service_id: 'S01'}) SET s.x = 1")
    graph.fetch(READ)
    assert len(trips.made) == 3


@pytest.mark.parametrize("query", [
    "CALL db.awaitIndexes(120)",
    "CREATE (:Fact {fact_id: 'F-TEST'})",
    "MATCH (n) DETACH DELETE n",
])
def test_only_plain_reads_are_kept(trips, query):
    graph.keep_rows(300)
    graph.fetch(query)
    graph.fetch(query)
    assert len(trips.made) == 2


def test_kept_rows_expire(trips, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(graph.time, "monotonic", lambda: now[0])
    graph.keep_rows(300)
    graph.fetch(READ)
    now[0] += 299
    graph.fetch(READ)
    now[0] += 2
    graph.fetch(READ)
    assert len(trips.made) == 2


def test_a_caller_cannot_change_kept_rows(trips):
    graph.keep_rows(300)
    graph.fetch(READ)[0]["list"].append(3)
    assert graph.fetch(READ) == [{"id": "S01", "list": [1, 2]}]


def test_kept_rows_cut_the_trips(fake):
    kept = costs.profile(DEV, SCRIPT, keep=300)
    assert round(kept.average("trips"), 1) == 3.3 and kept.most("trips") == 5
    assert [kept.total(f"trips {name}") for name in (
        "names", "about", "document standing")] == [1, 15, 19]
    assert graph._keep["seconds"] == 0


def test_kept_rows_change_no_answer(fake):
    fresh = costs.profile(DEV, SCRIPT).answers
    kept = costs.profile(DEV, SCRIPT, keep=300).answers
    assert kept == fresh


# ---------- Section 10.3: cheaper evidence, measured ----------

def test_the_printed_settings(fake):
    rows = [costs.setting_row(SCRIPT, k, read)
            for _, k, read in costs.SETTINGS]
    assert [(gate, held, round(words), round(tokens), passed)
            for gate, held, words, tokens, passed in rows] == [
        (67, 72, 232, 1337, 22), (67, 72, 203, 1306, 20),
        (66, 71, 224, 1372, 21), (65, 69, 216, 1354, 21)]
    assert costs.evidence.read_cited.__name__ == "read_cited"


# ---------- Section 10.4: model calls ----------

def test_the_printed_calls_and_price(fake):
    meter = costs.profile(DEV, SCRIPT)
    assert [(meter.total(f"model calls {job}"), meter.total(f"input {job}"),
             meter.total(f"output {job}"))
            for job in ("answer", "repair", "query")] == [
        (24, 21605, 1744), (9, 9129, 847), (3, 1363, 144)]
    cost_in, cost_out = costs.price(meter, 1.00, 4.00)
    assert (round(cost_in, 5), round(cost_out, 5)) == (0.00134, 0.00046)
    assert round((cost_in + cost_out) * 10_000, 2) == 17.93


def test_a_remembered_reply_saves_the_second_ask(fake):
    store = {}
    first = costs.profile(DEV, SCRIPT, remember=store)
    second = costs.profile(DEV, SCRIPT, remember=store)
    assert len(store) == 22                 # Q16 and Q19 never pass
    assert second.total("model calls") == 7  # 3 queries, 2 x 2 repairs
    assert [costs.said(a) for a in second.answers] == [
        costs.said(a) for a in first.answers]


def test_a_failed_reply_is_never_remembered():
    packet = Packet("Who owns S09?", (), {}, (), {})
    store = {}
    write = costs.remembered(lambda q, p, r=None: {"claims": "wrong"}, store)
    write("Who owns S09?", packet)
    assert store == {}


def test_the_key_holds_the_model_and_the_evidence(monkeypatch):
    packet = Packet("Who owns S09?", (), {}, (), {})
    other = Packet("Who owns S08?", (), {}, (), {})
    key = costs.evidence_key("Who owns S09?", packet)
    assert key != costs.evidence_key("Who owns S08?", other)
    monkeypatch.setenv("LLM_MODEL", "another-model")
    assert key != costs.evidence_key("Who owns S09?", packet)


def test_one_person_never_gets_another_persons_remembered_answer(fake):
    harbor = security.SCRIPTED_NAMES["harbor"]
    alone = costs.profile([harbor], SCRIPT, user="U01").answers
    store = {}
    costs.profile([harbor], SCRIPT, user="P02", remember=store)
    shared = costs.profile([harbor], SCRIPT, user="U01", remember=store)
    assert shared.answers == alone and shared.total("model calls") == 1


# ---------- Sections 10.5 and 10.6: many at once, and every check ----------

def test_eight_threads_give_the_same_answers(fake):
    alone = [costs.said(a) for a in costs.profile(DEV, SCRIPT).answers]
    at_once = costs.together(DEV, SCRIPT, workers=8)
    assert [costs.said(a) for a in at_once] == alone
    assert graph._keep["seconds"] == 0


def test_the_printed_comparison(fake):
    twice = DEV * 2
    before = costs.profile(twice, SCRIPT)
    after = costs.profile(twice, SCRIPT, keep=300, remember={})
    assert [(before.total(n), after.total(n)) for n in (
        "trips", "model calls", "input", "output")] == [
        (422, 83), (72, 43), (64194, 36894), (5470, 3319)]
    assert all(passed for passed, _ in costs.optimization_checks(
        SCRIPT, before, after))


# ---------- the real database ----------

def test_live_profile_matches_the_stand_in(live):
    meter = costs.profile(DEV, SCRIPT)
    assert [round(meter.average(name), 1) for _, name in costs.ROWS] == [
        8.8, 8.8, 1.1, 1.5, 11.5, 231.7, 1337.4, 114.0]


def test_live_kept_rows_equal_fresh_rows(live):
    fresh = costs.profile(DEV, SCRIPT).answers
    kept = costs.profile(DEV, SCRIPT, keep=300)
    assert kept.answers == fresh and kept.total("trips names") == 1


def test_live_every_saving_passes_its_checks(live):
    twice = DEV * 2
    before = costs.profile(twice, SCRIPT)
    after = costs.profile(twice, SCRIPT, keep=300, remember={})
    assert all(passed for passed, _ in costs.optimization_checks(
        SCRIPT, before, after))
