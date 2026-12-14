"""The assistant as a service: one way in for every request (Chapter 11)."""
import hashlib
import json
import secrets
import tempfile
import threading
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from contextlib import nullcontext
from functools import partial
from pathlib import Path

from neo4j.exceptions import Neo4jError, ServiceUnavailable

from meridian import answers, costs, graph, security, text_to_cypher
from meridian.config import PROJECT_ROOT, setting
from meridian.exposure import with_customers
from meridian.llm import ModelError
from meridian.routing import retrieve_routed

KEYS = PROJECT_ROOT / "runs" / "keys.json"
KEEP_ROWS = 300                     # seconds (Section 10.2)
MODEL_CALLS_AT_ONCE = 4
MODEL_WAIT = 30                     # seconds a request may wait for its turn


class Busy(RuntimeError):
    """Every model turn stayed taken for MODEL_WAIT seconds."""


FAILED = {
    ServiceUnavailable: "The knowledge graph cannot be reached.",
    Neo4jError: "The knowledge graph refused a query.",
    ModelError: "The language model did not give a usable reply.",
    Busy: "Too many questions are waiting for the model.",
}


# ---------- Section 11.1: who is asking ----------

def digest(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def new_key(user: str, keys: Path = KEYS) -> str:
    """Make a key for one person. Only its digest is stored, so the key
    is shown once and cannot be read back from the file."""
    if user not in security.USERS:
        raise ValueError(f"Unknown person: {user}")
    key = secrets.token_urlsafe(24)
    stored = json.loads(keys.read_text("utf-8")) if keys.exists() else {}
    stored[digest(key)] = user
    keys.parent.mkdir(parents=True, exist_ok=True)
    keys.write_text(json.dumps(stored, indent=1) + "\n", encoding="utf-8")
    return key


# ---------- Section 11.1: one writer for the audit log ----------

class Audit:
    """Number and append audit records, one at a time."""

    def __init__(self, path: Path):
        self.path, self.lock = path, threading.Lock()

    def add(self, record: dict) -> str:
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            number = (sum(1 for _ in self.path.open(encoding="utf-8"))
                      if self.path.exists() else 0)
            record = {**record, "request": f"A{number + 1:04}"}
            with self.path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record) + "\n")
            return record["request"]


# ---------- Section 11.1: the entry point ----------

class Service:
    """Everything a request needs, made once and shared by every thread."""

    def __init__(self, script: str | None = None, keys: Path = KEYS,
                 audit: Path = security.AUDIT):
        write_query, write_answer = costs.model_parts(script)
        self.turns = threading.BoundedSemaphore(MODEL_CALLS_AT_ONCE)
        self.retrieve = with_customers(partial(
            retrieve_routed, write=self.in_turn(write_query)))
        self.write = costs.remembered(self.in_turn(write_answer), {})
        self.keys, self.audit = keys, Audit(audit)
        self.counts, self.seconds = Counter(), []
        self.counting = threading.Lock()
        graph.keep_rows(KEEP_ROWS)

    def in_turn(self, call):
        """Let at most MODEL_CALLS_AT_ONCE model calls run together."""
        def waiting(*args, **kwargs):
            if not self.turns.acquire(timeout=MODEL_WAIT):
                raise Busy("no free turn")
            try:
                with self.counting:
                    self.counts["model calls"] += 1
                return call(*args, **kwargs)
            finally:
                self.turns.release()
        return waiting

    def user(self, key: str) -> str | None:
        if not key or not self.keys.exists():
            return None
        stored = json.loads(self.keys.read_text(encoding="utf-8"))
        return stored.get(digest(key))

    def ask(self, user: str, question: str) -> tuple[int, dict]:
        """Answer one question for one person. Every outcome is recorded,
        and a failure is reported as a failure, never as an answer."""
        began = time.perf_counter()
        with tempfile.TemporaryDirectory() as scratch:
            log = Path(scratch) / "audit.jsonl"
            try:
                answer = security.ask(user, question, self.retrieve,
                                      self.write, log)
            except tuple(FAILED) as error:
                reason = next(text for kind, text in FAILED.items()
                              if isinstance(error, kind))
                request = self.audit.add({
                    "time": datetime.now(timezone.utc).isoformat(
                        timespec="seconds"),
                    "user": user, "role": security.USERS[user]["role"],
                    "question": question, "status": "failed",
                    "reason": reason})
                self.finish("failed", began)
                return 503, {"request": request, "status": "failed",
                             "reason": reason}
            record = json.loads(log.read_text(encoding="utf-8"))
        request = self.audit.add(record)
        self.finish(answer.status, began)
        return 200, {"request": request, **asdict(answer)}

    def finish(self, status: str, began: float) -> None:
        with self.counting:
            self.counts[f"status {status}"] += 1
            self.seconds.append(time.perf_counter() - began)


# ---------- Section 11.1: the HTTP interface ----------

def loaded_passages() -> int:
    """Passages with an embedding: zero means the assistant cannot search."""
    rows = graph.trip("MATCH (c:Chunk) WHERE c.embedding IS NOT NULL "
                      "RETURN count(c) AS n", {})
    return rows[0]["n"]


def create_app(service: Service):
    from fastapi import FastAPI, Header
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, Field

    app = FastAPI(title="Meridian assistant")

    class Question(BaseModel):
        question: str = Field(min_length=3, max_length=500)

    @app.post("/ask")
    def ask(body: Question, authorization: str = Header(default="")):
        user = service.user(authorization.removeprefix("Bearer ").strip())
        if user is None:
            return JSONResponse({"detail": "Unknown or missing key."}, 401)
        code, reply = service.ask(user, body.question)
        return JSONResponse(reply, code)

    @app.get("/health")
    def health():
        try:
            passages = loaded_passages()
        except Exception as error:
            return JSONResponse({"status": "unavailable",
                                 "database": type(error).__name__}, 503)
        ready = passages > 0
        return JSONResponse({"status": "ready" if ready else "not ready",
                             "passages": passages}, 200 if ready else 503)

    @app.get("/metrics")
    def metrics():
        with service.counting:
            seconds = sorted(service.seconds)
            counts = dict(service.counts)
        def share(p):
            return round(seconds[int(p * (len(seconds) - 1))], 3) \
                if seconds else None
        return {"requests": len(seconds), **counts,
                "seconds p50": share(0.5), "seconds p95": share(0.95)}

    return app


# ---------- Section 11.2: a tour of the service, without a network ----------

TOUR = (("P02", "Who owns the Inventory API?"),
        ("P02", "Who owns the Inventory API?"),
        ("U01", security.SCRIPTED_NAMES["harbor"]),
        ("P02", "?"),
        ("P02", "Which customers use API Gateway as their entry service?"))


def tour(script: str) -> None:
    """Send real HTTP requests to the app in this process, and show what
    comes back. The last question is asked while the database is down."""
    from fastapi.testclient import TestClient

    from meridian.benchmark import Failing

    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        service = Service(script, folder / "keys.json", folder / "audit.jsonl")
        keys = {user: new_key(user, folder / "keys.json")
                for user in ("P02", "U01")}
        client = TestClient(create_app(service))

        def show(what, response):
            body = response.json()
            result = (body.get("detail") if response.status_code != 200
                      and "status" not in body else
                      f"{body['status']}, {body['request']}")
            if isinstance(result, list):
                result = result[0]["msg"]
            print(f"{what:<33}{response.status_code:>4}  {result}")

        show("POST /ask without a key",
             client.post("/ask", json={"question": TOUR[0][1]}))
        for number, (user, question) in enumerate(TOUR, start=1):
            down = number == len(TOUR)
            with Failing(ServiceUnavailable("stopped"), (graph, "trip")) \
                    if down else nullcontext():
                response = client.post("/ask", json={"question": question},
                                       headers={"Authorization":
                                                f"Bearer {keys[user]}"})
            show(f"POST /ask {user}, q{number}"
                 + (", database down" if down else ""), response)
        with Failing(ServiceUnavailable("stopped"), (graph, "trip")):
            health = client.get("/health")
        print(f"{'GET /health, database down':<33}{health.status_code:>4}  "
              f"{health.json()['status']}")
        health = client.get("/health")
        print(f"{'GET /health':<33}{health.status_code:>4}  "
              f"{health.json()['status']}, {health.json()['passages']} "
              "passages")
        metrics = client.get("/metrics").json()
        print("GET /metrics: " + ", ".join(
            f"{k} {v}" for k, v in metrics.items()
            if not k.startswith("seconds")))
    graph.keep_rows(0)


# ---------- Section 11.3: watching the service ----------

ALERTS = {"failed": 0.02, "withheld": 0.15}     # share of all requests


def report(audit: Path) -> tuple[list[tuple[str, int]], Counter, list[str]]:
    """Requests by status, failures by reason, and the alerts they raise."""
    records = [json.loads(line) for line in
               audit.read_text(encoding="utf-8").splitlines() if line]
    statuses = Counter(record["status"] for record in records)
    reasons = Counter(record["reason"] for record in records
                      if record["status"] == "failed")
    asked = Counter((record["user"], record["question"])
                    for record in records)
    rows = [(status, count) for status, count in statuses.most_common()]
    rows.append(("asked again by the same person",
                 sum(count - 1 for count in asked.values())))
    alerts = [f"{status} is {statuses[status] / len(records):.0%} of "
              f"requests (alert above {limit:.0%})"
              for status, limit in ALERTS.items()
              if statuses[status] / len(records) > limit]
    return rows, reasons, alerts


MORNING_REPEATS = 6
OUTAGE = 3


def morning(script: str, audit: Path) -> None:
    """A scripted morning: P02 asks the 24 dev questions and six of them
    again, Jordan Vale asks about Harbor Finance, Alice Morgan asks the
    question that reaches the planted instruction, and the database
    stops for three new questions at the end."""
    from meridian.benchmark import Failing, load

    questions = [item["question"] for item in load("dev")]
    asked = [("P02", q) for q in questions + questions[:MORNING_REPEATS]]
    asked += [("U01", security.SCRIPTED_NAMES["harbor"]),
              ("P01", security.SCRIPTED_NAMES["dataflow"])]
    asked += [("P02", item["question"]) for item in load("held-out")[:OUTAGE]]
    with tempfile.TemporaryDirectory() as scratch:
        made = Service(script, Path(scratch) / "keys.json", audit)
        try:
            for number, (user, question) in enumerate(asked):
                down = number >= len(asked) - OUTAGE
                with Failing(ServiceUnavailable("stopped"), (graph, "trip")) \
                        if down else nullcontext():
                    made.ask(user, question)
        finally:
            graph.keep_rows(0)


def show_report(audit: Path) -> None:
    if not audit.exists() or not audit.read_text(encoding="utf-8").strip():
        print(f"No requests recorded yet in {audit}")
        return
    rows, reasons, alerts = report(audit)
    total = sum(count for status, count in rows if status in STATUSES)
    print(f"{'Requests':<34}{total:>5}")
    for status, count in rows:
        share = f"{count / total:>6.0%}" if status in STATUSES else ""
        label = status.replace("_", " ").capitalize()
        print(f"{label:<34}{count:>5}{share}")
    for reason, count in reasons.most_common():
        print(f"  failed: {reason} ({count})")
    for alert in alerts:
        print(f"ALERT  {alert}")


STATUSES = ("answered", "partial", "conflict", "not_in_sources", "clarify",
            "withheld", "refused", "failed")


# ---------- Section 11.3: the nightly checks ----------

def nightly() -> list[tuple[str, str]]:
    """Checks that need no model, for a schedule: PASS, FAIL or NOTE."""
    from meridian import benchmark

    sets = benchmark.all_questions()
    now = {name: benchmark.found_by_question(benchmark.current(), questions)
           for name, questions in sets.items() if name != "held-out"}
    saved = json.loads(benchmark.BASELINE.read_text(encoding="utf-8"))
    lost, _ = benchmark.compare(saved, now)
    asked = [q["question"] for questions in sets.values() for q in questions]
    leaks = security.leak_rows(asked + list(security.ATTACKS.values()))[-1][2]
    checked, found = security.secrets()
    problems = len(security.findings())
    return [
        ("FAIL" if lost else "PASS",
         f"The regression gate loses nothing ({len(lost)} lost)"),
        ("FAIL" if leaks else "PASS",
         f"Nothing leaks once secured ({leaks} results)"),
        ("FAIL" if found else "PASS",
         f"No secret in {checked} documents, records and prompts"),
        ("NOTE", f"{problems} data problems wait for an owner "
                 "(python -m meridian.security governance)"),
    ]


# ---------- Section 11.5: back up what cannot be rebuilt ----------

KEPT = ("audit.jsonl", "keys.json", "incidents.sqlite")


def backup(target, runs: Path = KEYS.parent) -> list[str]:
    """Write the audit log, the keys and the incident runs to a .tar.gz
    file or stream. The graph is not included: it is rebuilt from data/."""
    import io
    import sqlite3
    import tarfile

    def add(archive, name, data: bytes):
        info = tarfile.TarInfo(name)
        info.size, info.mtime = len(data), int(time.time())
        archive.addfile(info, io.BytesIO(data))

    saved = []
    with tarfile.open(fileobj=target, mode="w:gz") as archive:
        for name in KEPT:
            path = runs / name
            if not path.exists():
                continue
            if name.endswith(".sqlite"):
                with tempfile.TemporaryDirectory() as scratch:
                    copy = Path(scratch) / name
                    with sqlite3.connect(path) as source, \
                            sqlite3.connect(copy) as into:
                        source.backup(into)
                    data = copy.read_bytes()
            else:
                data = path.read_bytes()
                data = data[:data.rfind(b"\n") + 1]   # whole lines only
            add(archive, name, data)
            saved.append(name)
    return saved


def restore(source: Path, folder: Path) -> list[str]:
    """Unpack a backup into a folder of your choice, never over runs/."""
    import tarfile

    if folder.resolve() == KEYS.parent.resolve():
        raise ValueError("Restore into a new folder, check it, then move it.")
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(source, mode="r:gz") as archive:
        names = [m.name for m in archive.getmembers() if m.name in KEPT]
        archive.extractall(folder, members=[archive.getmember(n)
                                            for n in names], filter="data")
    return names


def main() -> None:
    """python -m meridian.service run [script] | key <person> | try <script>
       | health | report [audit] | morning <script> | nightly
       | backup <file or -> | restore <file> <folder>"""
    import sys

    command, *args = sys.argv[1:] or ["run"]
    script = next((a for a in args if a.endswith(".json")), None)
    if command == "key":
        print(f"Key for {args[0]} (shown once, keep it secret):")
        print(new_key(args[0]))
    elif command == "run":
        import uvicorn

        uvicorn.run(create_app(Service(script)),
                    host=setting("SERVICE_HOST", "127.0.0.1"), port=8000)
    elif command == "try":
        tour(script)
    elif command == "report":
        show_report(Path(args[0]) if args else security.AUDIT)
    elif command == "morning":
        with tempfile.TemporaryDirectory() as scratch:
            audit = Path(scratch) / "audit.jsonl"
            morning(script, audit)
            show_report(audit)
    elif command == "nightly":
        results = nightly()
        for mark, name in results:
            print(f"{mark}  {name}")
        if any(mark == "FAIL" for mark, _ in results):
            raise SystemExit(1)
    elif command == "backup":
        if args[0] == "-":
            saved = backup(sys.stdout.buffer)
        else:
            with open(args[0], "wb") as target:
                saved = backup(target)
        print(f"Saved: {', '.join(saved) or 'nothing'}", file=sys.stderr)
    elif command == "restore":
        restored = restore(Path(args[0]), Path(args[1]))
        print(f"Restored into {args[1]}: {', '.join(restored)}")
    elif command == "health":            # for the container's health check
        from urllib.request import urlopen

        try:
            with urlopen("http://127.0.0.1:8000/health", timeout=5) as reply:
                print(reply.read().decode("utf-8"))
        except OSError as error:
            raise SystemExit(f"Not healthy: {error}")


if __name__ == "__main__":
    main()
