"""What a question costs, and which settings make it cheaper (Chapter 10)."""
import hashlib
import json
import math
import threading
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path

from meridian.config import setting
from meridian import (answers, evidence, graph, incident, memory, retrieval,
                      security, text_to_cypher, tools)

READERS = (retrieval, evidence, tools, memory, incident, security)
KINDS = {
    retrieval.NAMES: "names",
    retrieval.ABOUT: "about",
    retrieval.PATH: "path",
    retrieval.REACH: "reach",
    evidence.CITED: "cited passages",
    evidence.STANDING: "document standing",
    tools.DOCUMENT: "document",
}


def kind(query: str) -> str:
    if "VECTOR INDEX" in query:
        return "vector search"
    if "FULLTEXT INDEX" in query:
        return "keyword search"
    return KINDS.get(query, "other")


def tokens(characters: int) -> int:
    """An estimate: about four characters a token in English text. The
    provider's usage report has the exact count."""
    return math.ceil(characters / 4)


class Meter:
    """Count what each question uses: queries, trips to the database,
    embeddings, model calls and the tokens they carry."""

    def __init__(self):
        self.questions: list[Counter] = []
        self.answers = []
        self.used = Counter()

    def start(self) -> None:
        self.used = Counter()
        self.questions.append(self.used)

    def timed(self, name: str, function):
        def wrapped(*args, **kwargs):
            began = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                self.used[f"seconds {name}"] += time.perf_counter() - began
        return wrapped

    def asked(self, fetch):
        def counted(query: str, **parameters):
            self.used[f"asked {kind(query)}"] += 1
            self.used["asked"] += 1
            return fetch(query, **parameters)
        return counted

    def tripped(self, trip):
        def counted(query: str, parameters: dict):
            self.used[f"trips {kind(query)}"] += 1
            self.used["trips"] += 1
            return trip(query, parameters)
        return self.timed("database", counted)

    def written(self, name: str, run):
        def counted(query: str):
            for counter in ("asked", "trips"):
                self.used[counter] += 1
                self.used[f"{counter} {name}"] += 1
            return run(query)
        return self.timed("database", counted)

    def embedded(self, embed):
        def counted(texts: list[str]):
            self.used["embedded"] += len(texts)
            return embed(texts)
        return self.timed("embedding", counted)

    def model(self, job: str, system: str, user: str, schema: dict,
              reply: dict) -> None:
        self.used["model calls"] += 1
        self.used[f"model calls {job}"] += 1
        sent = tokens(len(system) + len(user) + len(json.dumps(schema)))
        received = tokens(len(json.dumps(reply)))
        for name in ("", f" {job}"):
            self.used["input" + name] += sent
            self.used["output" + name] += received

    def answer_writer(self, write):
        def metered(question, packet, rejected=None):
            if not rejected:
                self.used["items"] += len(packet.items)
                self.used["words"] += len(
                    evidence.packet_text(packet).split())
            reply = write(question, packet, rejected)
            self.model("repair" if rejected else "answer", answers.PROMPT,
                       answers.request(question, packet, rejected),
                       answers.SCHEMA, reply)
            return reply
        return self.timed("model", metered)

    def query_writer(self, write):
        def metered(question, rejected=None):
            reply = write(question, rejected)
            self.model("query", text_to_cypher.prompt(),
                       text_to_cypher.request(question, rejected),
                       text_to_cypher.SCHEMA, reply)
            return reply
        return self.timed("model", metered)

    @contextmanager
    def watching(self):
        """Count every query, trip and embedding while the block runs."""
        saved = []

        def swap(module, name, new):
            saved.append((module, name, getattr(module, name)))
            setattr(module, name, new)

        for module in READERS:
            swap(module, "fetch", self.asked(module.fetch))
        swap(graph, "trip", self.tripped(graph.trip))
        for module in (retrieval, evidence):
            swap(module, "embed", self.embedded(module.embed))
        swap(text_to_cypher, "database_problems", self.written(
            "written query check", text_to_cypher.database_problems))
        swap(text_to_cypher, "run_read_only", self.written(
            "written query", text_to_cypher.run_read_only))
        try:
            yield self
        finally:
            for module, name, old in reversed(saved):
                setattr(module, name, old)

    def average(self, name: str) -> float:
        return sum(q[name] for q in self.questions) / len(self.questions)

    def most(self, name: str) -> int:
        return max(q[name] for q in self.questions)

    def total(self, name: str) -> float:
        return sum(q[name] for q in self.questions)


def model_parts(script: str | None):
    """The query writer and the answer writer: saved replies or a model."""
    if script:
        return text_to_cypher.scripted(script), answers.scripted(script)
    return text_to_cypher.ask_model, answers.ask_model


def profile(questions: list[str], script: str | None = None,
            user: str = "P02", keep: float = 0, k: int = 5,
            remember: dict | None = None) -> Meter:
    """Ask each question as the assistant of Chapter 9 does, and count."""
    from meridian.exposure import with_customers
    from meridian.routing import retrieve_routed

    write_query, write_answer = model_parts(script)
    meter = Meter()
    write = meter.answer_writer(write_answer)
    if remember is not None:
        write = remembered(write, remember)
    retrieve = with_customers(partial(
        retrieve_routed, write=meter.query_writer(write_query), k=k))
    graph.keep_rows(keep)
    try:
        with meter.watching(), tempfile.TemporaryDirectory() as scratch:
            for question in questions:
                meter.start()
                began = time.perf_counter()
                meter.answers.append(security.ask(
                    user, question, retrieve, write,
                    Path(scratch) / "audit.jsonl"))
                meter.used["seconds total"] += time.perf_counter() - began
    finally:
        graph.keep_rows(0)
    return meter


# ---------- Section 10.3: cheaper evidence, measured ----------

SETTINGS = (("As built", 5, 2), ("Read 1 passage", 5, 1),
            ("Search for 4", 4, 2), ("Search for 3", 3, 2))


@contextmanager
def reading(passages: int):
    """Read this many passages of each document the facts name."""
    original = evidence.read_cited
    evidence.read_cited = partial(original, k=passages)
    try:
        yield
    finally:
        evidence.read_cited = original


def setting_row(script: str, k: int, read: int) -> tuple:
    """References found, evidence words and answers passed for a setting."""
    from meridian import benchmark
    from meridian.evidence import retrieve_assembled, strictly
    from meridian.exposure import with_customers

    sets = benchmark.all_questions()
    with reading(read):
        gate = strictly(partial(retrieve_assembled, retrieve=with_customers(
            partial(retrieval.retrieve_hybrid, k=k))))
        found = {name: sum(len(refs) for refs in benchmark.found_by_question(
                     gate, questions).values())
                 for name, questions in sets.items()}
        meter = profile([q["question"] for q in sets["dev"]], script, k=k)
    known = benchmark.names()
    passed = sum(not benchmark.grade(answer, item, known)
                 for answer, item in zip(meter.answers, sets["dev"]))
    return (found["dev"] + found["added"], found["held-out"],
            meter.average("words"), meter.average("input"), passed)


# ---------- Section 10.4: model calls ----------

REMEMBER_AT_MOST = 5000                  # replies; then start again
_remembering = threading.Lock()


def evidence_key(question: str, packet) -> str:
    """Everything that decides an answer: the rules, the model, and the
    message the model reads, which holds the question and the evidence
    exactly as this person's packet shows it."""
    text = json.dumps([answers.PROMPT, setting("LLM_MODEL"),
                       answers.request(question, packet)])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def remembered(write, store: dict):
    """An answer writer that reuses a reply which passed the checks for
    the same question and the same evidence."""
    def write_once(question, packet, rejected=None):
        key = evidence_key(question, packet)
        if not rejected and key in store:
            return store[key]
        reply = write(question, packet, rejected)
        if not answers.problems(reply, packet):
            with _remembering:
                if len(store) >= REMEMBER_AT_MOST:
                    store.clear()
                store[key] = reply
        return reply
    return write_once


def price(meter: Meter, per_million_in: float,
          per_million_out: float) -> tuple[float, float]:
    """The estimated cost of an average question, input and output."""
    return (meter.average("input") * per_million_in / 1_000_000,
            meter.average("output") * per_million_out / 1_000_000)


# ---------- Section 10.5: many questions at once ----------

def together(questions: list[str], script: str | None = None,
             workers: int = 8, user: str = "P02") -> list:
    """Ask the questions from several threads at once. They share one
    driver, the kept rows and the remembered replies."""
    from concurrent.futures import ThreadPoolExecutor

    from meridian.exposure import with_customers
    from meridian.routing import retrieve_routed

    write_query, write_answer = model_parts(script)
    retrieve = with_customers(partial(retrieve_routed, write=write_query))
    write = remembered(write_answer, {})
    graph.keep_rows(300)
    try:
        with tempfile.TemporaryDirectory() as scratch, \
                ThreadPoolExecutor(max_workers=workers) as pool:
            asked = [pool.submit(security.ask, user, question, retrieve,
                                 write, Path(scratch) / f"audit{n}.jsonl")
                     for n, question in enumerate(questions)]
            return [future.result() for future in asked]
    finally:
        graph.keep_rows(0)


def said(answer):
    """What a reader sees, without the notes of repairs made in this run."""
    return replace(answer, notes=())


# ---------- Section 10.6: every saving, checked ----------

def optimization_checks(script: str, before: Meter, after: Meter):
    """What the savings must not change, checked with them switched on."""
    from meridian import benchmark

    graph.keep_rows(300)
    try:
        now = {name: benchmark.found_by_question(benchmark.current(), qs)
               for name, qs in benchmark.all_questions().items()
               if name != "held-out"}
        saved = json.loads(benchmark.BASELINE.read_text(encoding="utf-8"))
        lost, _ = benchmark.compare(saved, now)
        sets = benchmark.all_questions()
        asked = [q["question"] for qs in sets.values() for q in qs]
        leaks = security.leak_rows(asked + list(security.ATTACKS.values()))
        checks = security.security_checks(script)
    finally:
        graph.keep_rows(0)
    return [
        ([said(a) for a in after.answers] == [said(b) for b in before.answers],
         "Every answer says the same"),
        (not lost, "The regression gate loses nothing"),
        (leaks[-1][2] == 0, "Nothing leaks once secured"),
        (all(passed for passed, _ in checks),
         f"The {len(checks)} security checks pass"),
    ]


def show_comparison(script: str) -> None:
    from meridian import benchmark

    questions = [item["question"] for item in benchmark.load("dev")] * 2
    before = profile(questions, script)
    after = profile(questions, script, keep=300, remember={})
    print(f"The {len(questions) // 2} dev questions, each asked twice, "
          "by P02")
    print(f"{'':<30}{'Before':>9}{'After':>9}")
    for label, name in (("Trips to the database", "trips"),
                        ("Model calls", "model calls"),
                        ("Model input, tokens (est.)", "input"),
                        ("Model output, tokens (est.)", "output")):
        print(f"{label:<30}{before.total(name):>9,.0f}"
              f"{after.total(name):>9,.0f}")
    for passed, name in optimization_checks(script, before, after):
        print(f"{'PASS' if passed else 'FAIL'}  {name}")


ROWS = (("Queries asked", "asked"), ("Trips to the database", "trips"),
        ("Texts embedded", "embedded"), ("Model calls", "model calls"),
        ("Evidence items", "items"), ("Evidence words", "words"),
        ("Model input, tokens (est.)", "input"),
        ("Model output, tokens (est.)", "output"))


def show_profile(meter: Meter, seconds: bool = False) -> None:
    print(f"{'For one question':<30}{'Average':>9}{'Most':>8}")
    for label, name in ROWS:
        print(f"{label:<30}{meter.average(name):>9,.1f}"
              f"{meter.most(name):>8,}")
    if seconds:
        for part in ("database", "embedding", "model", "total"):
            print(f"{'Seconds, ' + part:<30}"
                  f"{meter.average('seconds ' + part):>9.3f}")


def show_kinds(meter: Meter) -> None:
    names = sorted({key.split(" ", 1)[1] for q in meter.questions
                    for key in q if key.startswith("asked ")},
                   key=lambda name: (-meter.total("asked " + name), name))
    print(f"{'Query':<24}{'Asked':>7}{'Trips':>7}")
    for name in names:
        print(f"{name:<24}{meter.total('asked ' + name):>7,.0f}"
              f"{meter.total('trips ' + name):>7,.0f}")


def show_calls(meter: Meter) -> None:
    print(f"{'Model call':<14}{'Calls':>7}{'Input':>9}{'Output':>9}"
          f"{'Share of input':>16}")
    for job in ("answer", "repair", "query"):
        sent = meter.total(f"input {job}")
        calls = meter.total("model calls " + job)
        print(f"{job.capitalize():<14}{calls:>7.0f}{sent:>9,.0f}"
              f"{meter.total('output ' + job):>9,.0f}"
              f"{sent / meter.total('input'):>16.0%}")


def show_price(meter: Meter, prices: list[str]) -> None:
    per_in, per_out = (float(p) for p in prices)
    cost_in, cost_out = price(meter, per_in, per_out)
    print(f"Prices for one million tokens: {per_in:.2f} in, "
          f"{per_out:.2f} out")
    print(f"{'One question, input':<28}{cost_in:>10.5f}")
    print(f"{'One question, output':<28}{cost_out:>10.5f}")
    print(f"{'One question':<28}{cost_in + cost_out:>10.5f}")
    print(f"{'Ten thousand questions':<28}"
          f"{(cost_in + cost_out) * 10_000:>10.2f}")


def show_settings(script: str) -> None:
    print(f"{'Setting':<16}{'Gate':>6}{'Held-out':>10}{'Words':>8}"
          f"{'Tokens':>8}{'Passed':>8}")
    for label, k, read in SETTINGS:
        gate, held, words, tokens_in, passed = setting_row(script, k, read)
        print(f"{label:<16}{gate:>6}{held:>10}{words:>8.0f}{tokens_in:>8,.0f}"
              f"{passed:>8}")


def main() -> None:
    """python -m meridian.costs profile [script] [--keep] [--time]
       | queries [script] [--keep] | settings <script> | calls [script]
       | price [script] <input price> <output price> | compare <script>
       | together <script> [threads]"""
    import sys

    from meridian import benchmark

    command, *args = sys.argv[1:] or ["profile"]
    script = next((a for a in args if a.endswith(".json")), None)
    if command == "settings":
        show_settings(script)
        return
    if command == "compare":
        show_comparison(script)
        return
    if command == "together":
        workers = int(next((a for a in args if a.isdigit()), "8"))
        questions = [item["question"] for item in benchmark.load("dev")]
        alone = profile(questions, script).answers
        at_once = together(questions, script, workers)
        same = sum(said(a) == said(b) for a, b in zip(at_once, alone))
        print(f"{len(questions)} dev questions on {workers} threads at "
              "once, by P02")
        print(f"Answers that say the same as one at a time: {same} of "
              f"{len(questions)}")
        return
    questions = [item["question"] for item in benchmark.load("dev")]
    meter = profile(questions, script, keep=300 if "--keep" in args else 0)
    print(f"{len(questions)} dev questions, asked by P02"
          + (", rows kept" if "--keep" in args else ""))
    if command == "profile":
        show_profile(meter, "--time" in args)
    elif command == "queries":
        show_kinds(meter)
    elif command == "calls":
        show_calls(meter)
    elif command == "price":
        show_price(meter, [a for a in args if a != script][-2:])


if __name__ == "__main__":
    main()
