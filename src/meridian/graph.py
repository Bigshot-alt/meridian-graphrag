"""Load Meridian's records, documents, and evidence into Neo4j."""
import atexit
import copy
import json
import re
import threading
import time
from dataclasses import asdict
from datetime import date, datetime, timezone

from neo4j import GraphDatabase
from neo4j.exceptions import ServiceUnavailable

from meridian.config import required_setting, setting
from meridian.embeddings import load_vectors
from meridian.ingestion import (
    PROCESSED, SourceError, load_documents, load_records,
    load_source_documents,
)

KEYS = {
    "Service": "service_id", "Team": "team_id", "Person": "person_id",
    "Customer": "customer_id", "Incident": "incident_id",
    "Document": "document_id", "Chunk": "chunk_id", "Fact": "fact_id",
}
LINKS = {
    "DEPENDS_ON": ("Service", "Service"),
    "OWNED_BY": ("Service", "Team"),
    "MEMBER_OF": ("Person", "Team"),
    "ON_CALL_FOR": ("Person", "Team"),
    "USES": ("Customer", "Service"),
    "AFFECTED": ("Incident", "Service"),
    "INVOLVED_CUSTOMER": ("Incident", "Customer"),
    "DESCRIBES": ("Document", "Service"),
    "SUPERSEDES": ("Document", "Document"),
    "SUPPORTED_BY": ("Fact", "Chunk"),
}
REPEATABLE = {"ON_CALL_FOR"}


def read_jsonl(name: str) -> list[dict]:
    with (PROCESSED / name).open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def link(start: str, end: str, **properties) -> dict:
    return {"start": start, "end": end, "properties": properties}


def collect() -> tuple[dict[str, list], dict[str, list]]:
    """Turn the prepared sources into rows for nodes and links."""
    nodes = {label: [] for label in KEYS}
    links = {kind: [] for kind in LINKS}
    records = load_records()
    aliases = read_jsonl("aliases.jsonl")
    teams, people = {}, {}

    for row in records["service_catalog"]:
        sid, source = row["service_id"], row["record_id"]
        nodes["Service"].append({
            "service_id": sid,
            "name": row["service_name"],
            "criticality": row["criticality"],
            "purpose": row["purpose"],
            "owner_id": row["owner_id"],
            "aliases": sorted(
                a["alias"] for a in aliases if a["service_id"] == sid
            ),
            "source_id": source,
        })
        teams[row["team_id"]] = row["team_name"]
        people[row["owner_id"]] = (row["owner_name"], row["team_id"])
        links["OWNED_BY"].append(link(sid, row["team_id"], source_id=source))
        for needed in filter(None, row["dependency_ids"].split(";")):
            links["DEPENDS_ON"].append(link(sid, needed, source_id=source))

    for row in records["on_call"]:
        teams[row["team_id"]] = row["team_name"]
        people[row["person_id"]] = (row["person_name"], row["team_id"])
        links["ON_CALL_FOR"].append(link(
            row["person_id"], row["team_id"],
            source_id=row["record_id"],
            coverage_start=datetime.fromisoformat(row["coverage_start_utc"]),
            coverage_end=datetime.fromisoformat(row["coverage_end_utc"]),
        ))
    for team_id, name in sorted(teams.items()):
        nodes["Team"].append({"team_id": team_id, "name": name})
    for person_id, (name, team_id) in sorted(people.items()):
        nodes["Person"].append({"person_id": person_id, "name": name})
        links["MEMBER_OF"].append(link(person_id, team_id))

    for row in records["customers"]:
        cid, source = row["customer_id"], row["record_id"]
        nodes["Customer"].append({
            "customer_id": cid,
            "name": row["customer_name"],
            "sla_tier": row["sla_tier"],
            "availability_target": float(row["availability_target"]),
            "sla_document_id": row["sla_document_id"],
            "source_id": source,
        })
        links["USES"].append(
            link(cid, row["entry_service_id"], source_id=source)
        )

    for row in records["incidents"]:
        iid, source = row["incident_id"], row["record_id"]
        nodes["Incident"].append({
            "incident_id": iid,
            "date": date.fromisoformat(row["date"]),
            "severity": row["severity"],
            "status": row["status"],
            "summary": row["summary"],
            "origin_service_id": row["origin_service_id"],
            "report_document_id": row["report_document_id"],
            "recorded_effects": row["recorded_effects"],
            "source_id": source,
        })
        for item in filter(None, row["recorded_effects"].split(";")):
            sid, effect = item.split(":")
            if effect != "healthy":
                links["AFFECTED"].append(
                    link(iid, sid, effect=effect, source_id=source)
                )
        for cid in filter(None, row["affected_customer_ids"].split(";")):
            links["INVOLVED_CUSTOMER"].append(
                link(iid, cid, source_id=source)
            )

    for doc in load_source_documents():
        meta = doc.metadata
        nodes["Document"].append({
            "document_id": doc.document_id,
            "title": doc.title,
            "type": meta["Type"],
            "owner_id": meta["Owner"],
            "published_at": date.fromisoformat(meta["Published"]),
            "classification": meta["Classification"],
            "status": meta["Status"],
            "content_hash": doc.content_hash,
        })
        for sid in re.findall(r"S\d\d", meta.get("Services", "")):
            links["DESCRIBES"].append(link(doc.document_id, sid))
        if "Supersedes" in meta:
            links["SUPERSEDES"].append(
                link(doc.document_id, meta["Supersedes"])
            )

    vectors = load_vectors()
    for chunk in load_documents():
        row = asdict(chunk)
        if chunk.chunk_id in vectors:
            row["embedding"] = vectors[chunk.chunk_id]
        nodes["Chunk"].append(row)

    for record in read_jsonl("graph_records.jsonl"):
        fact_id = "F-{subject_id}-{object_id}-{source_id}".format(**record)
        nodes["Fact"].append({
            "fact_id": fact_id,
            "subject_id": record["subject_id"],
            "predicate": record["relationship"],
            "object_id": record["object_id"],
            "source_id": record["source_id"],
        })
        for chunk_id in record["evidence_chunk_ids"]:
            links["SUPPORTED_BY"].append(link(fact_id, chunk_id))
    return nodes, links


def dangling(nodes: dict[str, list], links: dict[str, list]) -> list[str]:
    """List every link whose start or end is not among the nodes."""
    ids = {
        label: {row[KEYS[label]] for row in rows}
        for label, rows in nodes.items()
    }
    problems = []
    for kind, rows in links.items():
        start, end = LINKS[kind]
        for row in rows:
            if row["start"] not in ids[start] or row["end"] not in ids[end]:
                problems.append(f"{kind} {row['start']} -> {row['end']}")
    return problems


def node_query(label: str) -> str:
    key = KEYS[label]
    return (
        f"UNWIND $rows AS row "
        f"MERGE (n:{label} {{{key}: row.{key}}}) "
        f"SET n = row, n.loaded_at = $stamp"
    )


def link_query(kind: str) -> str:
    start, end = LINKS[kind]
    each = " {source_id: row.properties.source_id}"
    return (
        f"UNWIND $rows AS row "
        f"MATCH (a:{start} {{{KEYS[start]}: row.start}}) "
        f"MATCH (b:{end} {{{KEYS[end]}: row.end}}) "
        f"MERGE (a)-[r:{kind}{each if kind in REPEATABLE else ''}]->(b) "
        f"SET r = row.properties, r.loaded_at = $stamp"
    )


SWEEP = (
    f"MATCH (n:{'|'.join(KEYS)}) WHERE n.loaded_at <> $stamp "
    f"DETACH DELETE n",
    "MATCH ()-[r]->() WHERE r.loaded_at <> $stamp DELETE r",
)
COUNTS = (
    "MATCH (n) RETURN labels(n)[0] AS name, count(*) AS total "
    "ORDER BY name",
    "MATCH ()-[r]->() RETURN type(r) AS name, count(*) AS total "
    "ORDER BY name",
)
CHECKS = {
    "Every fact has evidence": """
        MATCH (f:Fact)
        WHERE NOT EXISTS { (f)-[:SUPPORTED_BY]->(:Chunk) }
        RETURN f.fact_id AS id""",
    "Every fact matches a dependency": """
        MATCH (f:Fact)
        WHERE NOT EXISTS {
          MATCH (:Service {service_id: f.subject_id})
                -[:DEPENDS_ON]->(:Service {service_id: f.object_id})
        }
        RETURN f.fact_id AS id""",
    "Every chunk has its document": """
        MATCH (c:Chunk)
        WHERE NOT EXISTS {
          MATCH (:Document {document_id: c.document_id})
        }
        RETURN c.chunk_id AS id""",
    "Every service has an owning team": """
        MATCH (s:Service)
        WHERE NOT EXISTS { (s)-[:OWNED_BY]->(:Team) }
        RETURN s.service_id AS id""",
    "No two services share a name": """
        MATCH (s:Service)
        WITH toLower(trim(s.name)) AS name, collect(s.service_id) AS ids
        WHERE size(ids) > 1
        RETURN name AS id""",
}


def connect():
    return GraphDatabase.driver(
        required_setting("NEO4J_URI"),
        auth=(
            required_setting("NEO4J_USER"),
            required_setting("NEO4J_PASSWORD"),
        ),
    )


def write_all(tx, nodes: dict, links: dict, stamp: str) -> None:
    for label, rows in nodes.items():
        tx.run(node_query(label), rows=rows, stamp=stamp)
    for kind, rows in links.items():
        tx.run(link_query(kind), rows=rows, stamp=stamp)
    for query in SWEEP:
        tx.run(query, stamp=stamp)


def build_graph() -> None:
    """Make the graph match the prepared sources exactly."""
    nodes, links = collect()
    problems = dangling(nodes, links)
    if problems:
        raise SourceError("Links to missing records: " + "; ".join(problems))
    database = setting("NEO4J_DATABASE", "neo4j")
    stamp = datetime.now(timezone.utc).isoformat()
    with connect() as driver:
        driver.verify_connectivity()
        for label, key in KEYS.items():
            driver.execute_query(
                f"CREATE CONSTRAINT {label.lower()}_key IF NOT EXISTS "
                f"FOR (n:{label}) REQUIRE n.{key} IS UNIQUE",
                database_=database,
            )
        with driver.session(database=database) as session:
            session.execute_write(write_all, nodes, links, stamp)


def fetch(query: str, **parameters) -> list[dict]:
    """Run one query and return its rows as dictionaries. Plain reads can
    be kept for a while (see keep_rows). Anything else drops what was
    kept, because it may have changed the graph."""
    plain = PLAIN_READ.match(query) and not CHANGES.search(query)
    if not (plain and _keep["seconds"]):
        rows = trip(query, parameters)
        if not plain:
            forget()
        return rows
    key = (query, json.dumps(parameters, sort_keys=True, default=str))
    with _lock:
        kept = _kept.get(key)
    if kept is None or time.monotonic() - kept[0] > _keep["seconds"]:
        kept = (time.monotonic(), trip(query, parameters))
        with _lock:
            if len(_kept) >= KEEP_AT_MOST:
                _kept.clear()
            _kept[key] = kept
    return copy.deepcopy(kept[1])


# ---------- Section 10.2: one driver, and rows worth keeping ----------

PLAIN_READ = re.compile(r"\s*MATCH\b", re.IGNORECASE)
CHANGES = re.compile(r"\b(CREATE|MERGE|SET|DELETE|REMOVE|DROP|LOAD)\b",
                     re.IGNORECASE)
KEEP_AT_MOST = 2000                  # results; then start again
_keep = {"seconds": 0.0, "driver": None}
_kept: dict[tuple, tuple[float, list[dict]]] = {}
_lock = threading.Lock()


def shared_driver():
    """One driver for the whole process. It holds a pool of connections
    and is safe to share between threads."""
    with _lock:
        if _keep["driver"] is None:
            _keep["driver"] = connect()
            atexit.register(_keep["driver"].close)
        return _keep["driver"]


def trip(query: str, parameters: dict) -> list[dict]:
    """One round trip to the database."""
    records, _, _ = shared_driver().execute_query(
        query, parameters, database_=setting("NEO4J_DATABASE", "neo4j"))
    return [native(record.data()) for record in records]   # Python dates


def keep_rows(seconds: float) -> None:
    """Keep the rows of plain reads for this long; 0 keeps nothing. Turn
    it on only in a process that never loads the graph."""
    _keep["seconds"] = seconds
    forget()


def forget() -> None:
    with _lock:
        _kept.clear()


def failed_checks() -> dict[str, list]:
    """Return the quality checks that found something, with the IDs."""
    found = {name: fetch(query) for name, query in CHECKS.items()}
    return {name: [row["id"] for row in rows]
            for name, rows in found.items() if rows}


def native(value):
    """Neo4j's dates and times as Python's, so that a row prints the same
    whether it came from the database or from the stand-in."""
    if hasattr(value, "to_native"):
        return value.to_native()
    if isinstance(value, dict):
        return {key: native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [native(item) for item in value]
    return value


def main() -> None:
    try:
        build_graph()
    except SourceError as error:
        raise SystemExit(f"Graph not loaded. {error}")
    except ServiceUnavailable:
        raise SystemExit("Graph not loaded. Is the database running?")
    for title, query in zip(("Nodes", "Relationships"), COUNTS):
        rows = fetch(query)
        print(f"{title}: {sum(row['total'] for row in rows)}")
        for row in rows:
            print(f"  {row['name']} {row['total']}")
    failed = failed_checks()
    passed = len(CHECKS) - len(failed)
    print(f"Quality checks passed: {passed} of {len(CHECKS)}")
    for name, ids in failed.items():
        print(f"  FAILED: {name}: {', '.join(map(str, ids))}")


if __name__ == "__main__":
    main()
