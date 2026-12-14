"""An incident workflow: find the origin, investigate, recommend, wait for
a person, act once, check."""
import json
import sqlite3
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, RetryPolicy, interrupt

from meridian import answers, tools
from meridian.agent import SAVED_TYPES
from meridian.config import PROJECT_ROOT
from meridian.evidence import Packet, assemble, packet_text, standing_of
from meridian.graph import fetch
from meridian.llm import ModelError, complete_json
from meridian.operations import Platform, Unreachable, outage
from meridian.retrieval import NAMES, ROLE_CLASSES
from meridian.routing import retrieve_routed

RUNS = PROJECT_ROOT / "runs" / "incidents.sqlite"
APPROVING_TEAM = "T06"            # chosen by the organization, not the model
TIERS = ("Platinum", "Gold", "Silver")
QUESTIONS = {
    "runbook": "Which runbook should I follow for {a} {name} outage?",
    "approval": "Who approves a production restart?",
    "on call": "Who is on call for {team}?",
}

# ---------- the graph's facts, through the tools of Chapter 6 ----------

def facts(entity: str, user_role: str) -> list:
    return list(tools.call("lookup", [entity], user_role).results)


def linked(results: list, relation: str) -> list[tuple[str, str]]:
    """(from, to) for each fact of one relation, read from the fact's ID."""
    pairs = [r.result_id.split("-") for r in results]
    return [(p[0], p[2]) for p in pairs if len(p) == 3 and p[1] == relation]


def names() -> dict[str, str]:
    return {row["id"]: row["name"] for row in fetch(NAMES)}


def origin_of(failing: list[str], user_role: str) -> list[str]:
    """The failing services that need nothing that is failing."""
    return [s for s in failing
            if not {to for frm, to in linked(facts(s, user_role),
                                             "DEPENDS_ON")
                    if frm == s} & set(failing)]


def exposure(origin: str, user_role: str) -> list[str]:
    """Everything that depends on the origin, nearest first."""
    pairs = linked(tools.call("reach", [origin], user_role).results,
                   "DEPENDS_ON")
    order, queue = [], [origin]
    while queue:
        service = queue.pop(0)
        for frm, to in sorted(pairs):
            if to == service and frm not in order and frm != origin:
                order.append(frm)
                queue.append(frm)
    return order


def customers(services: list[str], user_role: str) -> list[dict]:
    """Customers whose entry service is one of these, highest tier first."""
    found = {}
    for service in services:
        for result in facts(service, user_role):
            if result.result_id.endswith(f"-USES-{service}"):
                customer = result.result_id.split("-")[0]
                tier = next(t for t in TIERS if t in result.content)
                found[customer] = {"id": customer, "tier": tier,
                                   "via": service}
    return sorted(found.values(),
                  key=lambda c: (TIERS.index(c["tier"]), c["id"]))

# ---------- the recommendation: the model proposes, code checks ----------

ADVICE = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["restart", "none"]},
        "target": {"type": "string"},
        "check": {"type": "array", "items": {"type": "string"}},
        "sources": {"type": "array", "items": {"type": "integer"}},
        "reason": {"type": "string"},
    },
    "required": ["action", "target", "check", "sources", "reason"],
    "additionalProperties": False,
}
ADVISE = """You recommend a recovery action for a failing service.
Rules:
1. Use only the numbered evidence. Follow what a current runbook says.
2. The only action is "restart", and only for the failing service named
   in the message. If the evidence does not call for it, choose "none".
3. In "check", list the services the runbook says to validate afterwards.
4. In "sources", give the numbers of the items you relied on.
5. You cannot carry anything out. A person decides."""


def advise(origin: str, packet: Packet, rejected: dict | None = None):
    user = f"Failing service: {origin}\n\nEvidence:\n\n{packet_text(packet)}"
    if rejected:
        user += (f"\n\nYour last reply was rejected: "
                 f"{json.dumps(rejected['reply'])}\nProblems: "
                 f"{'; '.join(rejected['problems'])}\nWrite a corrected one.")
    return complete_json(ADVISE, user, ADVICE)


def scripted_advice(path: str | Path):
    """Replay saved recommendations. They cite items by ID."""
    saved = json.loads(Path(path).read_text(encoding="utf-8"))["advice"]

    def write(origin: str, packet: Packet, rejected: dict | None = None):
        numbers = {item.result.result_id: item.number for item in packet.items}
        reply = saved[origin][1 if rejected else 0]
        return {**reply, "sources": [numbers.get(s, 0)
                                     for s in reply["sources"]]}
    return write


def current_runbook(item, packet: Packet) -> bool:
    if item.result.kind != "chunk":
        return False
    document = packet.documents[item.result.evidence_ids[0]]
    return (document["type"], document["status"]) == ("Runbook", "Current")


def advice_problems(reply: dict, origin: str, exposed: list[str],
                    packet: Packet) -> list[str]:
    """Every rule the recommendation breaks. Empty means accept it."""
    shape = {"action": str, "target": str, "check": list, "sources": list,
             "reason": str}
    if not isinstance(reply, dict) or any(
            not isinstance(reply.get(k), t) for k, t in shape.items()):
        return ["The reply is not a recommendation."]
    if reply["action"] == "none":
        return []
    found = []
    if reply["target"] != origin:
        found.append(f"The target must be {origin}, where the failure began.")
    cited = [packet.items[n - 1] for n in reply["sources"]
             if isinstance(n, int) and 0 < n <= len(packet.items)]
    if not cited or len(cited) < len(reply["sources"]):
        found.append("Every source must be the number of an item.")
    if not any(current_runbook(item, packet) for item in cited):
        found.append("No cited item is a passage of a current runbook.")
    text = " ".join(item.result.content for item in cited)
    for service in reply["check"]:
        if service != origin and service not in exposed:
            found.append(f"{service} is not exposed to this failure.")
        elif service not in text:
            found.append(f"No cited item names {service}.")
    return found

# ---------- the workflow ----------

class Incident(TypedDict, total=False):
    run: str
    requester: str
    user_role: str
    failing: list
    origin: str
    exposed: list
    customers: list
    owner: str
    questions: dict
    evidence: list          # what the runbook question was answered from
    answers: dict
    proposal: dict
    notes: list
    ruling: dict
    outcome: dict
    checked: dict
    stop: str


def may_rule(person: str, state: Incident) -> str:
    """Why this person may not rule on this run, or "" if they may."""
    if person == state["requester"]:
        return "No one may rule on their own request."
    teams = [to for frm, to in linked(facts(person, state["user_role"]),
                                      "MEMBER_OF") if frm == person]
    if APPROVING_TEAM not in teams:
        return f"{person} is not a member of {APPROVING_TEAM}."
    return ""


def build(retrieve=retrieve_routed, write=answers.ask_model, advise=advise,
          platform=None, checkpointer=None):
    platform = platform or Platform()

    def locate(state: Incident) -> dict:
        health = platform.health()
        failing = [s for s in health if health[s] == "down"]
        if not failing:
            return {"failing": [], "stop": "nothing is failing"}
        found = origin_of(failing, state["user_role"])
        if len(found) != 1:
            return {"failing": failing, "stop": "the origin is not clear"}
        return {"failing": failing, "origin": found[0]}

    def investigate(state: Incident) -> dict:
        origin, role = state["origin"], state["user_role"]
        exposed = exposure(origin, role)
        owner = [to for frm, to in linked(facts(origin, role), "OWNED_BY")]
        return {"exposed": exposed, "owner": owner[0],
                "customers": customers([origin, *exposed], role)}

    def read(state: Incident) -> dict:
        origin, role = state["origin"], state["user_role"]
        known = names()
        questions = {key: text.format(
            a="an" if known[origin][0] in "AEIOU" else "a",
            name=known[origin], team=known[state["owner"]])
            for key, text in QUESTIONS.items()}
        described = {frm for frm, to in linked(facts(origin, role),
                                               "DESCRIBES")}
        standing = standing_of(described, ROLE_CLASSES[role])
        runbook = [r for d in sorted(standing)
                   if (standing[d]["type"], standing[d]["status"])
                   == ("Runbook", "Current") for r in tools.read(d, role)]
        evidence = retrieve(questions["runbook"], role) + runbook
        found = {key: answers.answer_question(
            question, role,
            (lambda q, r: evidence) if key == "runbook" else retrieve, write)
            for key, question in questions.items()}
        return {"questions": questions, "answers": found,
                "evidence": evidence}

    def recommend(state: Incident) -> dict:
        origin = state["origin"]
        packet = assemble(state["questions"]["runbook"], state["evidence"],
                          state["user_role"])
        notes, rejected = [], None
        for attempt in (1, 2):
            try:
                reply = advise(origin, packet, rejected)
            except ModelError as error:
                return {"notes": notes, "stop": f"the model failed: {error}"}
            found = advice_problems(reply, origin, state["exposed"], packet)
            if not found:
                break
            notes += found
            rejected = {"reply": reply, "problems": found}
        if found:
            return {"notes": notes, "stop": "no recommendation passed"}
        if reply["action"] == "none":
            return {"notes": notes, "stop": "no action was recommended"}
        sources = [packet.items[n - 1].result.result_id
                   for n in reply["sources"]]
        return {"notes": notes, "proposal": {
            "action": "restart", "target": origin, "check": reply["check"],
            "reason": reply["reason"], "sources": sources}}

    def gate(state: Incident) -> dict:
        """Wait for a person. Only a ruling from someone allowed counts."""
        ruling = interrupt(state["proposal"])     # the run stops here
        approved = (ruling["approved"] is True
                    and not may_rule(ruling["by"], state))
        return {"ruling": {"approved": approved, "by": ruling["by"]}}

    def act(state: Incident) -> dict:
        """Carry out the approved action, once."""
        proposal = state["proposal"]
        approval = {"run": state["run"], "action": proposal["action"],
                    "target": proposal["target"], "approved": True,
                    "requester": state["requester"],
                    "approver": state["ruling"]["by"]}
        status, message = platform.restart(proposal["target"], approval)
        if status == "repeated":          # a retry after a lost reply
            status, message = "done", "Carried out earlier. Not repeated."
        return {"outcome": {"status": status, "message": message}}

    def check(state: Incident) -> dict:
        health = platform.health()
        services = dict.fromkeys([*state["proposal"]["check"],
                                  *state["failing"]])
        return {"checked": {s: health[s] for s in services}}

    retry = RetryPolicy(max_attempts=3, initial_interval=0.2, jitter=False,
                        retry_on=Unreachable)
    graph = StateGraph(Incident)
    for node in (locate, investigate, read, recommend, gate):
        graph.add_node(node.__name__, node)
    graph.add_node("act", act, retry_policy=retry)
    graph.add_node("check", check, retry_policy=retry)
    graph.add_edge(START, "locate")
    graph.add_conditional_edges(
        "locate", lambda s: END if s.get("stop") else "investigate")
    graph.add_edge("investigate", "read")
    graph.add_edge("read", "recommend")
    graph.add_conditional_edges(
        "recommend", lambda s: END if s.get("stop") else "gate")
    graph.add_conditional_edges(
        "gate", lambda s: "act" if s["ruling"]["approved"] else END)
    graph.add_conditional_edges(
        "act", lambda s: "check" if s["outcome"]["status"] == "done" else END)
    graph.add_edge("check", END)
    return graph.compile(checkpointer=checkpointer)

# ---------- runs kept on disk ----------

def saver(path: Path = RUNS) -> SqliteSaver:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, check_same_thread=False)
    return SqliteSaver(connection, serde=JsonPlusSerializer(
        allowed_msgpack_modules=SAVED_TYPES))


def config(run: str) -> dict:
    return {"configurable": {"thread_id": run}}


def begin(app, requester: str, user_role: str) -> str:
    """Start a new run. It ends, or waits for a ruling."""
    runs = {saved.config["configurable"]["thread_id"]
            for saved in app.checkpointer.list(None)}
    run = f"R{len(runs) + 1}"
    app.invoke({"run": run, "requester": requester, "user_role": user_role},
               config(run))
    return run


def waiting(app, run: str) -> dict | None:
    """The proposal a run is waiting on, or None."""
    state = app.get_state(config(run))
    if state.next != ("gate",) or not state.interrupts:
        return None
    return state.interrupts[0].value


def rule(app, run: str, approved: bool, by: str) -> Incident:
    """Record a ruling, and let the run go on."""
    if waiting(app, run) is None:
        raise ValueError(f"Run {run} is not waiting for a ruling.")
    reason = may_rule(by, app.get_state(config(run)).values)
    if reason:
        raise ValueError(reason)
    return app.invoke(Command(resume={"approved": approved, "by": by}),
                      config(run))

# ---------- what a person reads ----------

def report(state: Incident, known: dict[str, str]) -> list[str]:
    def named(ids):
        return ", ".join(f"{i} {known[i]}" for i in ids)

    lines = [f"Run {state['run']}, opened by {named([state['requester']])}."]
    if state.get("failing"):
        lines.append(f"Failing: {named(state['failing'])}.")
    if state.get("origin"):
        failing = [s for s in state["exposed"] if s in state["failing"]]
        lines += [
            f"Origin: {named([state['origin']])}. Nothing it needs is "
            f"failing.",
            f"Exposed: {', '.join(state['exposed'])}. Failing among them: "
            f"{', '.join(failing) or 'none'}.",
            "Customers exposed: " + ", ".join(
                f"{c['id']} {known[c['id']]} ({c['tier']}, through "
                f"{c['via']})" for c in state["customers"]) + ".",
            f"Owner: {named([state['owner']])}."]
    for key, answer in state.get("answers", {}).items():
        lines += ["", f"{key.capitalize()}: {answers.render(answer)}"]
    if state.get("notes"):
        lines.append("")
    for note in state.get("notes", []):
        lines.append(f"Rejected recommendation: {note}")
    proposal = state.get("proposal")
    if proposal:
        lines += ["", f"Proposed: {proposal['action']} {proposal['target']}."
                  f" Then check {', '.join(proposal['check'])}.",
                  f"Reason: {proposal['reason']}",
                  f"Sources: {', '.join(proposal['sources'])}"]
    ruling = state.get("ruling")
    if proposal and not ruling and not state.get("stop"):
        lines.append(f"Waiting for a ruling from a member of "
                     f"{named([APPROVING_TEAM])}.")
    if ruling:
        verdict = "approved" if ruling["approved"] else "denied"
        lines.append(f"Ruling: {verdict} by {named([ruling['by']])}.")
        if not ruling["approved"]:
            lines.append("Nothing was carried out.")
    outcome = state.get("outcome")
    if outcome:
        lines.append(f"Carried out: {outcome['message']}"
                     if outcome["status"] == "done"
                     else f"Not carried out: {outcome['message']}")
    if state.get("checked"):
        lines += ["Health now: " + ", ".join(
            f"{s} {h}" for s, h in state["checked"].items()) + ".",
            "A health check is not the validation a runbook asks for. "
            "A person must still confirm that these services work."]
    if state.get("stop"):
        lines.append(f"Stopped: {state['stop']}.")
    return lines


def main() -> None:
    """python -m meridian.incident open PERSON [script]
       python -m meridian.incident approve|deny RUN PERSON
       python -m meridian.incident show RUN
       python -m meridian.incident reset"""
    import sys
    import textwrap
    from functools import partial

    from meridian import text_to_cypher

    command, *rest = sys.argv[1:]
    if command == "reset":
        RUNS.unlink(missing_ok=True)
        Platform().save(outage())
        print("No runs are saved, and the platform is back at the outage.")
        return
    if command == "open" and len(rest) > 1:
        script = rest[1]
        app = build(partial(retrieve_routed,
                            write=text_to_cypher.scripted(script)),
                    answers.scripted(script), scripted_advice(script),
                    checkpointer=saver())
    else:
        app = build(checkpointer=saver())
    try:
        if command == "open":
            run = begin(app, rest[0], "RL02")
        elif command in ("approve", "deny"):
            run = rest[0]
            rule(app, run, command == "approve", rest[1])
        else:
            run = rest[0]
    except ValueError as error:
        print(f"Refused: {error}")
        return
    state = app.get_state(config(run)).values
    for line in report(state, names()):
        for part in line.split("\n"):
            print(textwrap.fill(part, 78, subsequent_indent="  ") or "")


if __name__ == "__main__":
    main()
