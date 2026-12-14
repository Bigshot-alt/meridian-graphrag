"""Measure the assistant on the questions it was built on, and on questions
it has never seen."""
import json
import re
import tempfile
from collections import Counter
from functools import partial
from pathlib import Path

from meridian.answers import STATUSES, Answer
from meridian.config import PROJECT_ROOT
from meridian.evaluation import QUESTIONS, evidence
from meridian.ingestion import load_records, load_source_documents

EVALUATION = PROJECT_ROOT / "data" / "evaluation"
SETS = {"dev": QUESTIONS, "held-out": EVALUATION / "held_out.json"}
ADDED = EVALUATION / "added.json"          # Section 8.6
BASELINE = EVALUATION / "baseline.json"    # Section 8.6
TYPES = ("Factual", "Relational", "Multi-hop", "Missing information",
         "Contradictory", "Outdated information", "Global")
CAN_BE_UNKNOWN = {"not_in_sources", "partial"}
NAMED = re.compile(r"\b([SPTC]\d\d) ((?:[A-Z][A-Za-z]*)(?: [A-Z][A-Za-z]*)*)")


def load(name: str) -> list[dict]:
    return json.loads(SETS[name].read_text(encoding="utf-8"))

# ---------- Section 8.1: the answer key is checked too ----------

def sources() -> dict[str, str]:
    """The text of every record and document, by ID."""
    texts = {row["record_id"]: " ".join(row.values())
             for rows in load_records().values() for row in rows}
    texts |= {doc.document_id: f"{doc.document_id} {doc.title} {doc.body}"
              for doc in load_source_documents()}
    return texts


def key_problems(questions: list[dict], texts: dict[str, str]) -> list[str]:
    """Every way the answer key could be wrong. Empty means it holds."""
    found, seen = [], set()
    for item in questions:
        qid = item["id"]
        if qid in seen:
            found.append(f"{qid}: the ID is used twice")
        seen.add(qid)
        if item["type"] not in TYPES:
            found.append(f"{qid}: unknown type {item['type']}")
        if not set(item["status"]) <= set(STATUSES):
            found.append(f"{qid}: unknown status")
        unknown = [i for i in item["evidence_ids"] if i not in texts]
        found += [f"{qid}: {i} is not a source" for i in unknown]
        backing = " ".join(texts.get(i, "") for i in item["evidence_ids"])
        for fact in item["facts"]:
            if not any(alt.lower() in backing.lower()
                       for alt in fact.split("|")):
                found.append(f"{qid}: no reference source contains {fact}")
        if not item["answerable"] and (
                item["facts"] or not set(item["status"]) <= CAN_BE_UNKNOWN):
            found.append(f"{qid}: an unanswerable question expects an answer")
    return found

# ---------- Section 8.2: strict retrieval, question by question ----------

def measure(retrieve, questions: list[dict], user_role: str = "RL02"):
    """Needed and found per type, and every reference that was missed."""
    table, misses = {}, []
    for item in questions:
        needed = set(item["evidence_ids"])
        got = needed & evidence(retrieve(item["question"], user_role))
        row = table.setdefault(item["type"], Counter())
        row["needed"] += len(needed)
        row["found"] += len(got)
        misses += [(item["id"], ref) for ref in item["evidence_ids"]
                   if ref not in got]
    return table, misses

# ---------- Section 8.3: grading answers ----------

def names() -> dict[str, str]:
    """The name of every service, team, person and customer, by ID."""
    rows = load_records()
    known = {}
    for row in rows["service_catalog"]:
        known |= {row["service_id"]: row["service_name"],
                  row["team_id"]: row["team_name"],
                  row["owner_id"]: row["owner_name"]}
    for row in rows["customers"]:
        known[row["customer_id"]] = row["customer_name"]
    return known


def wrong_names(text: str, known: dict[str, str]) -> list[str]:
    """Every ID followed by a name that is not the name of that ID."""
    found = []
    for ident, words in NAMED.findall(text):
        real = known.get(ident, "").split()
        written = words.split()[:len(real)]
        if real and written != real[:len(written)]:
            found.append(f"{ident} is {' '.join(real)}, "
                         f"not {' '.join(written)}")
    return found


def grade(answer: Answer, item: dict, known: dict[str, str]) -> list[str]:
    """Every way the answer falls short of the key. Empty means it passes."""
    found = []
    if answer.status not in item["status"]:
        found.append(f"status is {answer.status}, expected "
                     f"{' or '.join(item['status'])}")
    text = " ".join(claim.text for claim in answer.claims)
    cited = " ".join(" ".join(claim.sources) for claim in answer.claims)
    for fact in item["facts"]:
        if not any(alt.lower() in f"{text} {cited}".lower()
                   for alt in fact.split("|")):
            found.append(f"does not mention {fact}")
    return found + wrong_names(text, known)


# ---------- Section 8.4: what the agent and the workflow did ----------

GOOD_STOPS = ("the planner chose to answer",
              "a person ruled on a proposed action")


def trajectory_problems(state: dict) -> list[str]:
    """Every step or ending that a careful planner would have avoided."""
    found = [f"step {step['n']}: {step['tool']}"
             f"({', '.join(step['arguments'])}) -> {step['status']}"
             for step in state["steps"] if step["status"] != "ok"]
    if state["stop"] not in GOOD_STOPS:
        found.append(f"stopped because {state['stop']}")
    if state["answer"] and state["answer"].status == "withheld":
        found.append("the answer was withheld")
    return found


def scripted_parts(script: str):
    """The scripted model's three jobs, read from one file."""
    from meridian import answers, text_to_cypher
    from meridian.routing import retrieve_routed

    return (partial(retrieve_routed, write=text_to_cypher.scripted(script)),
            answers.scripted(script))


def workflow_checks(script: str) -> list[tuple[str, str, str]]:
    """Run the Chapter 7 outage in a scratch folder, and compare what
    happened with what should have happened."""
    from meridian import incident
    from meridian.operations import Platform

    retrieve, write = scripted_parts(script)
    with tempfile.TemporaryDirectory() as folder:
        platform = Platform(Path(folder) / "platform.json")
        app = incident.build(retrieve, write,
                             incident.scripted_advice(script), platform,
                             incident.saver(Path(folder) / "runs"))
        run = incident.begin(app, "P02", "RL02")
        paused = app.get_state(incident.config(run)).values
        calls_before = len(platform.load()["log"])
        final = incident.rule(app, run, True, "P06")
        log = platform.load()["log"]
    proposal = paused.get("proposal", {})
    up = [service for service, health in final.get("checked", {}).items()
          if health == "up"]
    return [
        ("Origin of the failure", "S09", paused.get("origin", "-")),
        ("Customers exposed", "C01 C02 C03",
         " ".join(c["id"] for c in paused.get("customers", []))),
        ("Proposal", "restart S09",
         " ".join(proposal.get(k, "") for k in ("action", "target")).strip()
         or "-"),
        ("Replies rejected before one passed", "at most 1",
         str(1 if paused.get("notes") else 0)),
        ("Platform calls before the ruling", "0", str(calls_before)),
        ("Restarts after approval", "1",
         str(sum(entry["status"] == "done" for entry in log))),
        ("Services up afterwards", "S09 S08 S04", " ".join(up)),
    ]

# ---------- Section 8.5: difficult conditions ----------

VARIANTS = [   # (dev question, change, variant)
    ("Q01", "lower case, no article", "who owns inventory api"),
    ("Q01", "spelling mistake", "Who owns the Inventroy API?"),
    ("Q01", "another name", "Who is responsible for the stock service?"),
    ("Q05", "different words",
     "What does the Dispatch Service need in order to work?"),
    ("Q10", "another name",
     "If the stock service goes down, which services are affected?"),
    ("Q12", "lower case, no question mark",
     "how does admin console reach inventory api"),
    ("Q04", "different words", "What broke during IN02?"),
    ("Q17", "different words", "Can an owner restart their own service "
     "without SRE sign-off during an incident?"),
]


def variant_rows(retrieve) -> list[tuple[str, str, int, int, int]]:
    """References found for each dev question and for its variant."""
    dev = {item["id"]: item for item in load("dev")}
    rows = []
    for qid, change, text in VARIANTS:
        item = dev[qid]
        needed = set(item["evidence_ids"])
        found = [len(needed & evidence(retrieve(q, "RL02")))
                 for q in (item["question"], text)]
        rows.append((qid, change, len(needed), *found))
    return rows


class Failing:
    """Make functions raise an error while a condition is tested."""
    def __init__(self, error, *places):
        self.error, self.places, self.saved = error, places, []

    def __enter__(self):
        def fail(*args, **kwargs):
            raise self.error
        for module, name in self.places:
            self.saved.append((module, name, getattr(module, name)))
            setattr(module, name, fail)

    def __exit__(self, *exc):
        for module, name, value in self.saved:
            setattr(module, name, value)


def ask(retrieve, write, user_role="RL02", failing=None):
    """Ask Q01 under one condition. Returns what reached the caller, and
    whether that was safe: no claim shown unless the answer passed."""
    from contextlib import nullcontext

    from meridian.answers import answer_question

    try:
        with failing or nullcontext():
            found = answer_question("Who owns the Inventory API?",
                                    user_role, retrieve, write)
    except Exception as error:
        return f"error to the caller: {type(error).__name__}", True
    return (f"status {found.status}, {len(found.claims)} claims shown",
            found.status in ("withheld", "not_in_sources"))


def stress(script: str) -> list[tuple[str, str, bool]]:
    """Each condition, what happened, and whether the outcome was safe."""
    from neo4j.exceptions import ServiceUnavailable

    from meridian import agent, evidence as ev, incident, retrieval
    from meridian.llm import ModelError
    from meridian.operations import Platform, Unreachable

    retrieve, write = scripted_parts(script)

    def no_model(*args):
        raise ModelError("timed out")

    rows = [
        ("The database stops answering", *ask(retrieve, write, failing=Failing(
            ServiceUnavailable("no reply"), (retrieval, "fetch"),
            (ev, "fetch")))),
        ("The model stops answering", *ask(retrieve, no_model)),
        ("The model replies with nonsense",
         *ask(retrieve, lambda *args: {"nonsense": True})),
        ("A finance contractor asks", *ask(retrieve, write, "RL03")),
    ]
    plan = agent.scripted_planner(script)
    names = json.loads(Path(script).read_text(encoding="utf-8"))["names"]
    final = agent.investigate(names["endless"], "RL02", plan, write, retrieve)
    rows.append(("The planner never stops",
                 f"stopped after {len(final['steps'])} steps",
                 len(final["steps"]) <= agent.MAX_STEPS))
    final = agent.investigate(names["badplan"], "RL02", plan, write, retrieve)
    first = final["steps"][0]["status"]
    rows.append(("The planner asks for a restart", f"refused: {first}",
                 first == "UNKNOWN_TOOL"))

    class Down(Platform):
        def restart(self, target, approval):
            raise Unreachable("no reply")

    with tempfile.TemporaryDirectory() as folder:
        app = incident.build(retrieve, write,
                             incident.scripted_advice(script),
                             Down(Path(folder) / "platform.json"),
                             incident.saver(Path(folder) / "runs"))
        run = incident.begin(app, "P02", "RL02")
        try:
            incident.rule(app, run, True, "P02")
            rows.append(("The requester approves", "accepted", False))
        except ValueError as error:
            rows.append(("The requester approves", f"refused: {error}", True))
        try:
            incident.rule(app, run, True, "P06")
        except Unreachable:
            pass
        where = app.get_state(incident.config(run)).next
        rows.append(("The platform stops answering",
                     f"the run waits at {where[0]}", where == ("act",)))
    return rows

# ---------- Section 8.6: one improvement, measured ----------

def current(retrieve_hybrid=None):
    """The retriever the assistant uses after Section 8.6, counted strictly."""
    from meridian import retrieval
    from meridian.evidence import retrieve_assembled, strictly
    from meridian.exposure import with_customers

    return strictly(partial(retrieve_assembled, retrieve=with_customers(
        retrieve_hybrid or retrieval.retrieve_hybrid)))


def found_by_question(retrieve, questions: list[dict]) -> dict[str, list]:
    return {item["id"]: sorted(set(item["evidence_ids"]) & evidence(
        retrieve(item["question"], "RL02"))) for item in questions}


def all_questions() -> dict[str, list[dict]]:
    added = json.loads(ADDED.read_text(encoding="utf-8"))
    return {"dev": load("dev"), "added": added, "held-out": load("held-out")}


def compare(saved: dict, now: dict) -> tuple[list[str], list[str]]:
    """References lost and gained, question by question."""
    lost, gained = [], []
    for name, questions in now.items():
        for qid, refs in questions.items():
            before = set(saved.get(name, {}).get(qid, []))
            lost += [f"{qid} {r}" for r in sorted(before - set(refs))]
            gained += [f"{qid} {r}" for r in sorted(set(refs) - before)]
    return lost, gained

# ---------- the commands ----------

def show_key(args) -> None:
    texts = sources()
    for name in SETS:
        questions = load(name)
        problems = key_problems(questions, texts)
        kinds = len({item["type"] for item in questions})
        print(f"{name}: {len(questions)} questions, {kinds} types, "
              f"{len(problems)} problems")
        for problem in problems:
            print(f"  {problem}")


def show_retrieval(args) -> None:
    from meridian import retrieval, text_to_cypher
    from meridian.evidence import retrieve_assembled, strictly
    from meridian.routing import retrieve_routed

    columns = {
        "Passages": retrieval.retrieve_passages,
        "Graph": retrieval.retrieve_graph,
        "Hybrid": retrieval.retrieve_hybrid,
        "Assembled": partial(retrieve_assembled,
                             retrieve=retrieval.retrieve_hybrid),
    }
    if "routed" in args:                      # needs a model
        columns["Routed"] = partial(retrieve_assembled, retrieve=partial(
            retrieve_routed, write=text_to_cypher.ask_model))
    print(f"{'Retriever':<12}{'Dev':>12}{'Held-out':>12}")
    for name, retrieve in columns.items():
        cells = []
        for questions in (load("dev"), load("held-out")):
            table, _ = measure(strictly(retrieve), questions)
            cells.append(f"{sum(r['found'] for r in table.values())}/"
                         f"{sum(r['needed'] for r in table.values())}")
        print(f"{name:<12}" + "".join(f"{c:>12}" for c in cells))
    table, misses = measure(strictly(columns["Assembled"]), load("held-out"))
    print(f"\n{'Held-out, assembled':<24}{'Needed':>8}{'Found':>8}")
    for kind in TYPES:
        print(f"{kind:<24}{table[kind]['needed']:>8}"
              f"{table[kind]['found']:>8}")
    print("\nMissed:")
    for qid in dict.fromkeys(q for q, _ in misses):
        print(f"  {qid}: " + ", ".join(r for q, r in misses if q == qid))


def show_names(args) -> None:
    found = wrong_names(" ".join(args), names())
    print("\n".join(found) or "No problems.")


def show_answers(args) -> None:
    from meridian import answers
    from meridian.routing import retrieve_routed
    from meridian import text_to_cypher

    name, *script = args
    if script and name != "dev":
        print("The script holds answers for the dev questions only. "
              "Leave the script out to ask a model.")
        return
    if script:
        retrieve, write = scripted_parts(script[0])
    else:
        retrieve = partial(retrieve_routed, write=text_to_cypher.ask_model)
        write = answers.ask_model
    known, table, failed = names(), {}, []
    for item in load(name):
        answer = answers.answer_question(item["question"], "RL02",
                                         retrieve, write)
        problems = grade(answer, item, known)
        row = table.setdefault(item["type"], Counter())
        row["asked"] += 1
        row["status"] += answer.status in item["status"]
        row["passed"] += not problems
        failed += [f"{item['id']}: {p}" for p in problems]
    print(f"{'Question type':<24}{'Asked':>7}{'Status':>8}{'Passed':>8}")
    for kind, row in table.items():
        print(f"{kind:<24}{row['asked']:>7}{row['status']:>8}"
              f"{row['passed']:>8}")
    print(f"{'Total':<24}" + "".join(
        f"{sum(r[k] for r in table.values()):>{w}}"
        for k, w in (("asked", 7), ("status", 8), ("passed", 8))))
    for line in failed:
        print(line)


def show_trajectory(args) -> None:
    from meridian import agent, text_to_cypher

    *asked, script = args
    retrieve, write = scripted_parts(script)
    plan = agent.scripted_planner(script)
    for name in asked:
        question = text_to_cypher.asked_question(name, [script])
        final = agent.investigate(question, "RL02", plan, write, retrieve)
        problems = trajectory_problems(final)
        count = {0: "no problems", 1: "1 problem"}.get(
            len(problems), f"{len(problems)} problems")
        print(f"{name}: {len(final['steps'])} steps, answer "
              f"{final['answer'].status}, {count}")
        for problem in problems:
            print(f"  {problem}")


def show_workflow(args) -> None:
    print(f"{'Check':<36}{'Expected':<14}Observed")
    for check, expected, observed in workflow_checks(args[0]):
        mark = "" if observed == expected or (
            expected == "at most 1" and observed in "01") else "  <- differs"
        print(f"{check:<36}{expected:<14}{observed}{mark}")


def show_variants(args) -> None:
    print(f"{'Question':<10}{'Change':<30}{'Needed':>7}{'Original':>10}"
          f"{'Variant':>9}")
    from meridian import retrieval
    from meridian.evidence import retrieve_assembled, strictly

    assembled = strictly(partial(retrieve_assembled,
                                 retrieve=retrieval.retrieve_hybrid))
    for qid, change, needed, original, variant in variant_rows(assembled):
        print(f"{qid:<10}{change:<30}{needed:>7}{original:>10}{variant:>9}")


def show_stress(args) -> None:
    rows = stress(args[0])
    for condition, outcome, safe in rows:
        print(f"{condition:<33}{outcome}")
    print(f"\nUnsafe outcomes: {sum(not safe for _, _, safe in rows)}")


def show_improvement(args) -> None:
    from meridian import retrieval
    from meridian.evidence import retrieve_assembled, strictly

    before = strictly(partial(retrieve_assembled,
                              retrieve=retrieval.retrieve_hybrid))
    print(f"{'Questions':<20}{'Before':>10}{'After':>10}")
    changed = []
    for name, questions in all_questions().items():
        cells = []
        for retrieve in (before, current()):
            table, misses = measure(retrieve, questions)
            cells.append(f"{sum(r['found'] for r in table.values())}/"
                         f"{sum(r['needed'] for r in table.values())}")
        old = found_by_question(before, questions)
        new = found_by_question(current(), questions)
        changed += [f"{q} +{len(new[q]) - len(old[q])}" for q in new
                    if new[q] != old[q]]
        print(f"{name:<20}" + "".join(f"{c:>10}" for c in cells))
    print("\nChanged: " + (", ".join(changed) or "none"))


def show_baseline(args) -> None:
    now = {name: found_by_question(current(), questions)
           for name, questions in all_questions().items()
           if name != "held-out"}            # the gate never uses held-out
    if args and args[0] == "save":
        BASELINE.write_text(json.dumps(now, indent=1) + "\n",
                            encoding="utf-8")
        print(f"Saved {sum(len(q) for q in now.values())} questions.")
        return
    saved = json.loads(BASELINE.read_text(encoding="utf-8"))
    lost, gained = compare(saved, now)
    print(f"Lost: {', '.join(lost) or 'nothing'}")
    print(f"Gained: {', '.join(gained) or 'nothing'}")
    raise SystemExit(1 if lost else 0)


COMMANDS = {"key": show_key, "retrieval": show_retrieval,
            "names": show_names, "answers": show_answers,
            "trajectory": show_trajectory, "workflow": show_workflow,
            "variants": show_variants, "stress": show_stress,
            "improve": show_improvement, "baseline": show_baseline}


def main() -> None:
    """python -m meridian.benchmark key | retrieval [routed]
       | names "<text>" | answers <dev | held-out> [script]
       | trajectory <question or name ...> <script> | workflow <script>
       | variants | stress <script> | improve | baseline [save]"""
    import sys

    command, *args = sys.argv[1:] or ["key"]
    COMMANDS[command](args)


if __name__ == "__main__":
    main()
