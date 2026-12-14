"""Let a language model write a graph query, inside strict limits."""
import json
import logging
import re
from pathlib import Path

from neo4j import NotificationSeverity, unit_of_work
from neo4j.exceptions import Neo4jError

from meridian.config import setting
from meridian.graph import connect
from meridian.llm import ModelError, complete_json
from meridian.retrieval import ROLE_CLASSES, fact, show

log = logging.getLogger(__name__)

NODES = {
    "Service": ["service_id", "name", "aliases", "criticality", "purpose",
                "owner_id", "source_id"],
    "Team": ["team_id", "name"],
    "Person": ["person_id", "name"],
    "Customer": ["customer_id", "name", "sla_tier", "availability_target",
                 "sla_document_id", "source_id"],
    "Incident": ["incident_id", "date", "severity", "status", "summary",
                 "origin_service_id", "report_document_id", "source_id"],
}
LINKS = {
    "DEPENDS_ON": ("Service", "Service", ["source_id"]),
    "OWNED_BY": ("Service", "Team", ["source_id"]),
    "MEMBER_OF": ("Person", "Team", []),
    "ON_CALL_FOR": ("Person", "Team",
                    ["coverage_start", "coverage_end", "source_id"]),
    "USES": ("Customer", "Service", ["source_id"]),
    "AFFECTED": ("Incident", "Service", ["effect", "source_id"]),
    "INVOLVED_CUSTOMER": ("Incident", "Customer", ["source_id"]),
}
FORBIDDEN = {"CREATE", "MERGE", "SET", "DELETE", "REMOVE", "DROP", "CALL",
             "LOAD", "FOREACH"}
MAX_HOPS, MAX_ROWS, SECONDS = 4, 20, 5
SOURCE = re.compile(r"\b(?:SC|CU|IR|OC)\d\d\b|\bD\d\d\b")

SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string"}, "reason": {"type": "string"}},
    "required": ["query", "reason"],
    "additionalProperties": False,
}
PROMPT = """You write one Cypher query for a Neo4j graph that describes \
the services of a company called Meridian.

Nodes and their properties:
{nodes}

Relationships, in their only direction, and their properties:
{links}

A DEPENDS_ON B means that service A needs service B. Identifiers look
like S09, T02, P04, C01 and IN01. "date" is a date. "coverage_start" and
"coverage_end" are date-times.

Rules:
1. Write one read-only query that starts with MATCH. Use only the labels,
   relationship types and properties listed above.
2. Return properties, never whole nodes. Always return the source_id of
   every record the answer rests on. When you count, also return
   collect(x.source_id) AS source_id.
3. A path may be at most {hops} relationships long. Write it as
   -[:DEPENDS_ON]->{{1,{hops}}}.
4. If the graph cannot answer the question, return an empty query and
   say why in "reason". Otherwise leave "reason" empty."""


def prompt() -> str:
    nodes = "\n".join(
        f"(:{label} {{{', '.join(names)}}})" for label, names in NODES.items()
    )
    links = "\n".join(
        f"(:{start})-[:{kind} {{{', '.join(names)}}}]->(:{end})"
        for kind, (start, end, names) in LINKS.items()
    ).replace(" {}", "")
    return PROMPT.format(nodes=nodes, links=links, hops=MAX_HOPS)


def ask_model(question: str, rejected: dict | None = None) -> dict:
    """Ask for a query. `rejected` holds an earlier query and its problems."""
    return complete_json(prompt(), request(question, rejected), SCHEMA)


def request(question: str, rejected: dict | None = None) -> str:
    """The user message of a query call."""
    user = f"Question: {question}"
    if rejected:
        user += (
            f"\n\nYour last query was rejected.\nQuery: {rejected['query']}"
            f"\nProblems: {'; '.join(rejected['problems'])}"
            "\nWrite a corrected query."
        )
    return user


def scripted(path: str | Path):
    """Replay saved replies: one list of replies for each question."""
    replies = json.loads(Path(path).read_text(encoding="utf-8"))["replies"]
    declined = [{"query": "", "reason": "no scripted reply"}]

    def write(question: str, rejected: dict | None = None) -> dict:
        saved = replies.get(question, declined)
        return saved[min(1 if rejected else 0, len(saved) - 1)]
    return write


def asked_question(asked: str, script: list[str]) -> str:
    """Accept a question, an ID such as Q03, or a name from the script."""
    from meridian.evaluation import question_text

    if script:
        saved = json.loads(Path(script[0]).read_text(encoding="utf-8"))
        asked = saved["names"].get(asked, asked)
    return question_text(asked)


# ---------- the checks ----------

KNOWN = {name for names in NODES.values() for name in names}
KNOWN |= {name for *_, names in LINKS.values() for name in names}
KNOWN |= {"year", "month", "day"}            # the parts of a date


def bare(query: str) -> str:
    """The query with its quoted text emptied, so words in it are ignored."""
    return re.sub(r"'[^']*'|\"[^\"]*\"", "''", query)


def writes(query: str) -> list[str]:
    """The forbidden words in a query, compared as whole words."""
    words = set(re.findall(r"[A-Z_]+", bare(query).upper()))
    return sorted(words & FORBIDDEN)


def labels_used(text: str) -> set[str]:
    groups = re.findall(r"[(\[]\s*\w*\s*:\s*([A-Za-z][\w|&!:]*)", text)
    return {name for group in groups for name in re.split(r"[|&!:]+", group)
            if name}


def properties_used(text: str) -> set[str]:
    return set(re.findall(r"\.([a-z_]\w*)", text)
               + re.findall(r"[{,]\s*([a-z_]\w*)\s*:", text))


def unlabelled_node(text: str) -> bool:
    labelled = set(re.findall(r"\(\s*(\w+)\s*:", text))
    nodes = re.findall(r"(?<!\w)\(\s*(\w*)\s*[){]", text)
    return any(name not in labelled for name in nodes)


def unlimited_path(text: str) -> bool:
    if re.search(r"\]\s*-\s*>?\s*[+*]|\[[^\]]*\*", text):
        return True                           # ->+ or ->* or [:TYPE*]
    for low, comma, high in re.findall(
            r"\{\s*(\d*)\s*(,?)\s*(\d*)\s*\}", text):
        limit = high if comma else low
        if (low or high) and (not limit or int(limit) > MAX_HOPS):
            return True
    return False


def problems(query: str) -> list[str]:
    """Every rule the text of a query breaks. An empty list means none."""
    text, found = bare(query), []
    if ";" in text or not re.match(r"\s*MATCH\b", text, re.IGNORECASE):
        found.append("must be one query that starts with MATCH")
    if "$" in text:
        found.append("may not use parameters")
    found += [f"may not use {word}" for word in writes(query)]
    if unlabelled_node(text):
        found.append("every node needs a label")
    found += [f"unknown label or relationship type: {name}"
              for name in sorted(labels_used(text) - set(NODES) - set(LINKS))]
    found += [f"unknown property: {name}"
              for name in sorted(properties_used(text) - KNOWN)]
    if unlimited_path(text):
        found.append(f"a path needs an upper limit of {MAX_HOPS} steps")
    if "source_id" not in re.split(r"\bRETURN\b", text, flags=re.I)[-1]:
        found.append("does not return a source_id")
    return found


def database_problems(query: str) -> list[str]:
    """Ask Neo4j to plan the query without running it."""
    try:
        with connect() as driver:
            _, summary, _ = driver.execute_query(
                "EXPLAIN " + query,
                database_=setting("NEO4J_DATABASE", "neo4j"),
            )
    except Neo4jError as error:
        return [f"database: {str(error.message or error).splitlines()[0]}"]
    found = [
        f"database: {status.status_description}"
        for status in summary.gql_status_objects
        if status.is_notification
        and status.severity == NotificationSeverity.WARNING
    ]
    if summary.query_type != "r":
        found.append("database: the query is not read-only")
    return found


# ---------- running an accepted query ----------

@unit_of_work(timeout=SECONDS)
def read(tx, query: str) -> list[dict]:
    return [record.data() for record in tx.run(query).fetch(MAX_ROWS)]


def run_read_only(query: str) -> list[dict]:
    """Run in a read transaction, for a few seconds, for a few rows."""
    with connect() as driver:
        with driver.session(
            database=setting("NEO4J_DATABASE", "neo4j")
        ) as session:
            return session.execute_read(read, query)


def shown(value) -> str:
    if hasattr(value, "to_native"):          # a Neo4j date or time
        value = value.to_native()
    if isinstance(value, list):
        return ", ".join(sorted(shown(item) for item in value))
    return str(value)


def row_fact(row: dict):
    """One returned row as a graph fact, with the records it names."""
    content = ", ".join(f"{key}: {shown(value)}" for key, value in row.items())
    ids = sorted(set(SOURCE.findall(content)))
    return fact("+".join(ids), content, ids)


def write_query(question: str, write=ask_model) -> tuple[str, list[str]]:
    """Return an accepted query, or "" and the reasons there is none."""
    notes, rejected = [], None
    for attempt in (1, 2):
        reply = write(question, rejected)
        query = reply["query"].strip()
        if not query:
            return "", notes + [reply["reason"] or "the model wrote no query"]
        found = problems(query) or database_problems(query)
        if not found:
            return query, notes
        log.warning("Query rejected for %r: %s", question, "; ".join(found))
        notes += found
        if writes(query):
            break                         # a write is refused, never repaired
        rejected = {"query": query, "problems": found}
    return "", notes


def retrieve_cypher(question: str, user_role: str, write=ask_model):
    """Graph facts from a query the model wrote for this question."""
    if "Internal" not in ROLE_CLASSES[user_role]:
        return []
    try:
        query, _ = write_query(question, write)
        rows = run_read_only(query) if query else []
    except (ModelError, Neo4jError, ValueError) as error:
        log.warning("No rows for %r: %s", question, error)
        rows = []
    results = {}
    for row in rows:
        result = row_fact(row)
        if result.evidence_ids:
            results.setdefault(result.result_id, result)
    return list(results.values())


def main() -> None:
    """python -m meridian.text_to_cypher "<question, ID or name>" [script]"""
    import sys
    import textwrap

    asked, *script = sys.argv[1:]
    question = asked_question(asked, script)
    log.setLevel(logging.ERROR)           # the notes are printed instead
    query, notes = write_query(
        question, scripted(script[0]) if script else ask_model)
    print(question)
    for note in notes:
        print(f"Note: {note}")
    if not query:
        raise SystemExit("No query was run.")
    print("Query:")
    print(textwrap.indent(query, "    "))
    show([row_fact(row) for row in run_read_only(query)])


if __name__ == "__main__":
    main()
