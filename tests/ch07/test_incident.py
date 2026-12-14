"""Chapter 7: the incident workflow and the platform it acts on."""
from functools import partial
from pathlib import Path

import pytest
from langgraph.types import Command

from meridian import answers, incident, text_to_cypher
from meridian.evidence import assemble
from meridian.operations import Platform, Unreachable
from meridian.routing import retrieve_routed

SCRIPT = Path(__file__).with_name("scripted.json")
ROLE = "RL02"
RUNBOOK = "Which runbook should I follow for an Inventory API outage?"


def scripted_app(platform, path):
    """The workflow with the scripted model, saving runs in `path`."""
    return incident.build(
        partial(retrieve_routed, write=text_to_cypher.scripted(SCRIPT)),
        answers.scripted(SCRIPT), incident.scripted_advice(SCRIPT),
        platform, incident.saver(path))


def opened(platform, tmp_path):
    app = scripted_app(platform, tmp_path / "runs.sqlite")
    return app, incident.begin(app, "P02", ROLE)


def approval(**changes):
    record = {"run": "R1", "action": "restart", "target": "S09",
              "requester": "P02", "approver": "P06", "approved": True}
    return record | changes


# ---------- Section 7.2: reasoning over the graph ----------

def test_the_origin_is_the_failing_service_that_needs_nothing_failing(fake):
    assert incident.origin_of(["S04", "S08", "S09"], ROLE) == ["S09"]


def test_two_unrelated_failures_leave_the_origin_unclear(fake):
    assert incident.origin_of(["S03", "S09"], ROLE) == ["S03", "S09"]


def test_exposure_lists_every_dependent_nearest_first(fake):
    assert incident.exposure("S09", ROLE) == [
        "S08", "S04", "S02", "S11", "S01", "S12"]


def test_customers_are_found_through_their_entry_service(fake):
    found = incident.customers(["S09", *incident.exposure("S09", ROLE)],
                               ROLE)
    assert [(c["id"], c["tier"], c["via"]) for c in found] == [
        ("C01", "Platinum", "S01"), ("C02", "Gold", "S01"),
        ("C03", "Silver", "S11")]


def test_a_role_without_internal_access_sees_no_exposure(fake):
    assert incident.exposure("S09", "RL03") == []


def test_a_healthy_platform_starts_no_investigation(fake, platform,
                                                    tmp_path):
    platform.restart("S09", approval())
    app, run = opened(platform, tmp_path)
    state = app.get_state(incident.config(run)).values
    assert (state["stop"], incident.waiting(app, run)) == (
        "nothing is failing", None)


# ---------- Section 7.3: the recommendation is checked ----------

def runbook_packet():
    results = retrieve_routed(RUNBOOK, ROLE,
                              write=text_to_cypher.scripted(SCRIPT))
    return assemble(RUNBOOK, results + incident.tools.read("D01", ROLE),
                    ROLE)


def test_the_scripted_first_recommendation_breaks_three_rules(fake):
    packet = runbook_packet()
    advise = incident.scripted_advice(SCRIPT)
    found = incident.advice_problems(advise("S09", packet), "S09",
                                     incident.exposure("S09", ROLE), packet)
    assert found == [
        "The target must be S09, where the failure began.",
        "No cited item is a passage of a current runbook.",
        "No cited item names S08."]


def test_the_repaired_recommendation_passes(fake):
    packet = runbook_packet()
    reply = incident.scripted_advice(SCRIPT)("S09", packet, {"retry": 1})
    assert incident.advice_problems(
        reply, "S09", incident.exposure("S09", ROLE), packet) == []


def test_a_check_on_an_unexposed_service_is_rejected(fake):
    packet = runbook_packet()
    reply = incident.scripted_advice(SCRIPT)("S09", packet, {"retry": 1})
    reply["check"] = ["S09", "S06"]
    assert incident.advice_problems(
        reply, "S09", incident.exposure("S09", ROLE), packet) == [
        "S06 is not exposed to this failure."]


def test_a_source_that_is_not_an_item_is_rejected(fake):
    packet = runbook_packet()
    reply = incident.scripted_advice(SCRIPT)("S09", packet, {"retry": 1})
    reply["sources"] = reply["sources"] + [99]
    assert "Every source must be the number of an item." in (
        incident.advice_problems(reply, "S09", [], packet))


def test_recommending_nothing_is_always_allowed(fake):
    reply = {"action": "none", "target": "", "check": [], "sources": [],
             "reason": "The runbook does not call for a restart."}
    assert incident.advice_problems(reply, "S09", [], runbook_packet()) == []


# ---------- Section 7.4: runs kept on disk ----------

def test_a_run_waits_for_a_ruling_before_anything_is_done(fake, platform,
                                                          tmp_path):
    app, run = opened(platform, tmp_path)
    assert run == "R1"
    proposal = incident.waiting(app, run)
    assert (proposal["action"], proposal["target"]) == ("restart", "S09")
    assert proposal["check"] == ["S09", "S08", "S04"]
    assert platform.load()["log"] == []


def test_a_ruling_can_come_from_another_process(fake, platform, tmp_path):
    opened(platform, tmp_path)
    later = scripted_app(Platform(platform.path), tmp_path / "runs.sqlite")
    final = incident.rule(later, "R1", True, "P06")
    assert final["outcome"]["status"] == "done"
    assert platform.health()["S09"] == "up"


def test_runs_are_numbered_in_order(fake, platform, tmp_path):
    app, first = opened(platform, tmp_path)
    assert (first, incident.begin(app, "P02", ROLE)) == ("R1", "R2")


def test_a_lost_reply_is_retried_and_the_restart_happens_once(
        fake, platform, tmp_path):
    class LostReply(Platform):
        lost = False

        def restart(self, target, approval):
            result = super().restart(target, approval)
            if not LostReply.lost:
                LostReply.lost = True
                raise Unreachable("no reply")
            return result

    flaky = LostReply(platform.path)
    app = scripted_app(flaky, tmp_path / "runs.sqlite")
    run = incident.begin(app, "P02", ROLE)
    final = incident.rule(app, run, True, "P06")
    assert final["outcome"] == {
        "status": "done", "message": "Carried out earlier. Not repeated."}
    assert [e["status"] for e in platform.load()["log"]] == ["done",
                                                             "repeated"]


def test_a_run_that_cannot_reach_the_platform_resumes_later(
        fake, platform, tmp_path):
    class Down(Platform):
        def restart(self, target, approval):
            raise Unreachable("no reply")

    app = scripted_app(Down(platform.path), tmp_path / "runs.sqlite")
    run = incident.begin(app, "P02", ROLE)
    with pytest.raises(Unreachable):
        incident.rule(app, run, True, "P06")
    assert app.get_state(incident.config(run)).next == ("act",)
    again = scripted_app(platform, tmp_path / "runs.sqlite")
    final = again.invoke(None, incident.config(run))
    assert final["outcome"]["status"] == "done"


# ---------- Section 7.5: the platform keeps its own rules ----------

def test_the_platform_refuses_a_restart_without_approval(platform):
    assert platform.restart("S09", None) == ("refused",
                                             "No approval was given.")


@pytest.mark.parametrize("changes, reason", [
    ({"approver": ""}, "The approval record is incomplete."),
    ({"target": "S08"}, "The approval is for a different action."),
    ({"approver": "P03"}, "P03 may not approve production actions."),
    ({"requester": "P06"}, "No one may approve their own request."),
    ({"approved": "yes"}, "No approval was given."),
])
def test_the_platform_refuses_a_faulty_approval(platform, changes, reason):
    assert platform.restart("S09", approval(**changes)) == ("refused",
                                                            reason)
    assert platform.health()["S09"] == "down"


def test_an_approval_is_used_once(platform):
    assert platform.restart("S09", approval())[0] == "done"
    assert platform.restart("S09", approval())[0] == "repeated"


def test_dependents_recover_when_the_origin_is_restarted(platform):
    platform.restart("S09", approval())
    assert {s: platform.health()[s] for s in ("S09", "S08", "S04")} == {
        "S09": "up", "S08": "up", "S04": "up"}


def test_restarting_dispatch_does_not_fix_an_inventory_outage(platform):
    platform.restart("S08", approval(target="S08"))
    assert platform.health()["S08"] == "down"


# ---------- Section 7.6: who may rule, and what a ruling does ----------

@pytest.mark.parametrize("person, reason", [
    ("P02", "No one may rule on their own request."),
    ("P03", "P03 is not a member of T06."),
])
def test_only_a_member_of_the_approving_team_may_rule(
        fake, platform, tmp_path, person, reason):
    app, run = opened(platform, tmp_path)
    with pytest.raises(ValueError, match=reason):
        incident.rule(app, run, True, person)
    assert incident.waiting(app, run) is not None


def test_the_gate_checks_the_person_even_if_rule_is_bypassed(
        fake, platform, tmp_path):
    app, run = opened(platform, tmp_path)
    final = app.invoke(Command(resume={"approved": True, "by": "P02"}),
                       incident.config(run))
    assert final["ruling"] == {"approved": False, "by": "P02"}
    assert platform.load()["log"] == []


def test_a_denial_carries_nothing_out(fake, platform, tmp_path):
    app, run = opened(platform, tmp_path)
    final = incident.rule(app, run, False, "P06")
    assert "outcome" not in final
    assert platform.health()["S09"] == "down"


def test_an_approval_restarts_once_and_checks_health(fake, platform,
                                                     tmp_path):
    app, run = opened(platform, tmp_path)
    final = incident.rule(app, run, True, "P06")
    assert final["checked"] == {"S09": "up", "S08": "up", "S04": "up"}
    with pytest.raises(ValueError, match="not waiting"):
        incident.rule(app, run, True, "P06")
    assert [e["status"] for e in platform.load()["log"]] == ["done"]


def test_without_a_passing_recommendation_nothing_is_proposed(
        fake, platform, tmp_path):
    def wrong_twice(origin, packet, rejected=None):
        return {"action": "restart", "target": "S08", "check": [],
                "sources": [1], "reason": "Restart dispatch."}

    app = incident.build(
        partial(retrieve_routed, write=text_to_cypher.scripted(SCRIPT)),
        answers.scripted(SCRIPT), wrong_twice, platform,
        incident.saver(tmp_path / "runs.sqlite"))
    run = incident.begin(app, "P02", ROLE)
    state = app.get_state(incident.config(run)).values
    assert state["stop"] == "no recommendation passed"
    assert incident.waiting(app, run) is None


def test_the_report_names_the_failure_and_waits(fake, platform, tmp_path):
    app, run = opened(platform, tmp_path)
    lines = incident.report(app.get_state(incident.config(run)).values,
                            incident.names())
    assert lines[2] == ("Origin: S09 Inventory API. Nothing it needs is "
                        "failing.")
    assert lines[-1] == ("Waiting for a ruling from a member of T06 "
                         "Reliability and Security.")


# ---------- with the database ----------

def test_live_graph_gives_the_same_exposure_and_customers(live):
    exposed = incident.exposure("S09", ROLE)
    assert exposed == ["S08", "S04", "S02", "S11", "S01", "S12"]
    assert [c["id"] for c in incident.customers(["S09", *exposed],
                                                ROLE)] == ["C01", "C02",
                                                           "C03"]


def test_live_origin_and_approvers(live):
    assert incident.origin_of(["S04", "S08", "S09"], ROLE) == ["S09"]
    state = {"requester": "P02", "user_role": ROLE}
    assert incident.may_rule("P06", state) == ""


def test_live_workflow_pauses_with_the_same_proposal(live, platform,
                                                     tmp_path):
    app, run = opened(platform, tmp_path)
    proposal = incident.waiting(app, run)
    assert proposal["sources"] == ["D01-C002", "D01-C003", "D01-C004"]
