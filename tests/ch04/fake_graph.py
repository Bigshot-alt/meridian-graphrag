"""A stand-in for the database, so Chapter 4 can be tested without one.

`fake_fetch` answers the queries of meridian.retrieval from the same rows
the loader sends to Neo4j, and from the search results that the real
database returned (recorded_search.json). The live tests in
test_retrieval.py check that Neo4j gives the same answers.
"""
import json
import re
from pathlib import Path

from collections import Counter

from meridian import retrieval, text_to_cypher
from meridian.graph import KEYS, LINKS, collect

RECORDED = json.loads(
    (Path(__file__).parent / "recorded_search.json").read_text(encoding="utf-8")
)
SCRIPT = json.loads(
    (Path(__file__).parent / "scripted_queries.json").read_text(encoding="utf-8")
)["replies"]
ENTITY = set(retrieval.ENTITY.split("|"))


def words(text: str) -> str:
    return " ".join(re.findall(r"[A-Za-z0-9]+", text))


BY_TEXT = {text: qid for qid, text in RECORDED["queries"].items()}
BY_WORDS = {words(text): qid for qid, text in RECORDED["queries"].items()}


def fake_embed(texts: list[str]) -> list[str]:
    return texts          # the question itself stands in for its vector


class FakeGraph:
    def __init__(self):
        self.nodes, self.links = collect()
        self.by_id = {
            row[KEYS[label]]: (label, row)
            for label, rows in self.nodes.items() for row in rows
        }
        self.needs = {}
        for row in self.links["DEPENDS_ON"]:
            self.needs.setdefault(row["start"], []).append(row)
        self.support = {}
        facts = {row["fact_id"]: row for row in self.nodes["Fact"]}
        for row in self.links["SUPPORTED_BY"]:
            fact = facts[row["start"]]
            self.support.setdefault(
                (fact["subject_id"], fact["object_id"]), []).append(row["end"])

    def fetch(self, query: str, **params) -> list[dict]:
        if query == retrieval.NAMES:
            return [
                {"label": label, "name": row["name"],
                 "aliases": row.get("aliases", []), "id": row[KEYS[label]]}
                for label in ("Service", "Team", "Person", "Customer")
                for row in self.nodes[label]
            ]
        if query == retrieval.ABOUT:
            return self.about(params["id"])
        if query == retrieval.PATH:
            found = self.paths(params["a"], params["b"], limit=None)
            best = min(found, key=len, default=None)
            return self.edge_rows([best] if best else [], params["allowed"])
        if query == retrieval.REACH:
            found = [p for start in self.needs
                     for p in self.paths(start, params["id"], limit=4)]
            return self.edge_rows(found, params["allowed"])
        if "SEARCH c IN" in query:
            return self.search(query, **params)
        raise AssertionError(f"Unexpected query: {query[:60]}")

    def about(self, entity_id: str) -> list[dict]:
        if entity_id not in self.by_id or self.by_id[entity_id][0] not in ENTITY:
            return []
        label, node = self.by_id[entity_id]
        person = self.by_id.get(node.get("owner_id"), (None, {}))[1]
        owner = person.get("name")
        rows = []
        for kind, links in self.links.items():
            if not set(LINKS[kind]) <= ENTITY:
                continue
            for link in links:
                for outgoing, here, there in ((True, "start", "end"),
                                              (False, "end", "start")):
                    if link[here] == entity_id and (
                            outgoing or link["start"] != link["end"]):
                        rows.append({
                            "label": label, "node": node, "owner": owner,
                            "relationship": kind,
                            "outgoing": outgoing, "details": link["properties"],
                            "other": self.by_id[link[there]][1],
                        })
        return rows or [{"label": label, "node": node, "owner": owner,
                         "relationship": None,
                         "outgoing": None, "details": None, "other": None}]

    def paths(self, start: str, goal: str, limit):
        found, frontier = [], [[edge] for edge in self.needs.get(start, [])]
        while frontier:
            path = frontier.pop(0)
            if path[-1]["end"] == goal:
                found.append(path)
            if limit is None and found:
                continue          # shortest search: stop extending
            if limit is None or len(path) < limit:
                frontier += [path + [e] for e in self.needs.get(path[-1]["end"], [])]
        return found

    def edge_rows(self, paths, allowed) -> list[dict]:
        rows = {}
        for path in paths:
            for step, edge in enumerate(path):
                a, b = self.by_id[edge["start"]][1], self.by_id[edge["end"]][1]
                chunks = [
                    c for c in self.support.get((edge["start"], edge["end"]), [])
                    if self.by_id[c][1]["classification"] in allowed
                ]
                # Cypher groups the same edge at the same step into one row
                key = (step, edge["start"], edge["end"],
                       edge["properties"]["source_id"])
                rows[key] = {
                    "step": step, "source": a["service_id"],
                    "source_name": a["name"], "target": b["service_id"],
                    "target_name": b["name"],
                    "source_id": edge["properties"]["source_id"],
                    "chunks": sorted(set(chunks)),
                }
        return sorted(rows.values(),
                      key=lambda r: (r["step"], r["source"], r["target"]))

    def search(self, query: str, **params) -> list[dict]:
        if "VECTOR INDEX" in query:
            recorded = RECORDED["vector"][BY_TEXT[params["target"]]]
        else:
            recorded = RECORDED["keyword"][BY_WORDS[params["target"]]]
        rows = []
        for chunk_id, score in recorded:
            chunk = self.by_id[chunk_id][1]
            if chunk["classification"] in params["allowed"]:
                rows.append({
                    "id": chunk_id, "document_id": chunk["document_id"],
                    "text": chunk["text"],
                    "classification": chunk["classification"], "score": score,
                })
        rows.sort(key=lambda r: (-r["score"], r["id"]))
        return rows[: params["k"]]


    # ---------- Section 4.4: queries written by the scripted model ----------

    def name(self, entity_id: str) -> str:
        return self.by_id[entity_id][1]["name"]

    def expected_rows(self) -> dict[str, list[dict]]:
        """What each scripted query must return, worked out in Python."""
        platinum = [
            {"customer_id": c["customer_id"], "name": c["name"],
             "sla_tier": c["sla_tier"], "source_id": c["source_id"]}
            for c in self.nodes["Customer"] if c["sla_tier"] == "Platinum"
        ]
        roster = sorted((
            {"engineer": self.name(link["start"]),
             "team": self.name(link["end"]),
             "coverage_start": link["properties"]["coverage_start"],
             "source_id": link["properties"]["source_id"]}
            for link in self.links["ON_CALL_FOR"]
            if (link["properties"]["coverage_start"].month,
                link["properties"]["coverage_start"].day) == (9, 18)
        ), key=lambda row: row["source_id"])
        hit = Counter(link["start"] for link in self.links["AFFECTED"])
        incidents = [
            {"incident": iid, "severity": self.by_id[iid][1]["severity"],
             "services": count, "source_id": self.by_id[iid][1]["source_id"]}
            for iid, count in sorted(hit.items(), key=lambda kv: -kv[1])
        ]
        owned = {}
        for link in self.links["OWNED_BY"]:
            owned.setdefault(self.name(link["end"]), []).append(
                link["properties"]["source_id"])
        teams = [
            {"team": team, "services": len(ids), "source_id": sorted(ids)}
            for team, ids in sorted(
                owned.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        ]
        rows = {
            "Which customer has the Platinum SLA?": platinum,
            "Can the September 18 on-call roster identify today's "
            "authorized on-call engineer?": roster,
            "Which incident affected the most services?": incidents,
            "Which team owns the most services?": teams,
        }
        return {SCRIPT[question][-1]["query"]: found
                for question, found in rows.items()}

    def explain(self, query: str) -> list[str]:
        """The scripted queries that pass the text checks are valid Cypher."""
        if query in self.expected_rows():
            return []
        raise AssertionError(f"The stand-in cannot plan: {query[:60]}")

    def run(self, query: str) -> list[dict]:
        return self.expected_rows()[query][: text_to_cypher.MAX_ROWS]


def install(monkeypatch) -> FakeGraph:
    graph = FakeGraph()
    monkeypatch.setattr(retrieval, "fetch", graph.fetch)
    monkeypatch.setattr(retrieval, "embed", fake_embed)
    monkeypatch.setattr(text_to_cypher, "database_problems", graph.explain)
    monkeypatch.setattr(text_to_cypher, "run_read_only", graph.run)
    return graph


def clean(value):
    """Make database rows and stand-in rows comparable."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()
                if k not in ("loaded_at", "embedding")}
    if isinstance(value, list):
        items = [clean(v) for v in value]
        # collect() promises no order; the code sorts before it prints
        return sorted(items) if all(isinstance(v, str) for v in items) else items
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    return str(value)[:10]          # dates and times: compare the day


def rows(found) -> list[str]:
    return sorted(json.dumps(clean(row), sort_keys=True, default=str)
                  for row in found)
