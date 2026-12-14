"""Find evidence for a question: passages, graph facts, or both."""
import re
import textwrap
from collections import defaultdict
from dataclasses import replace

from meridian.embeddings import embed
from meridian.graph import fetch
from meridian.models import RetrievalResult
from meridian.resolution import normalize

ROLE_CLASSES = {
    "RL01": ["Public", "Internal"],
    "RL02": ["Public", "Internal"],
    "RL03": ["Public"],
}
POOL = 10

PASSAGES = """
    MATCH (c:Chunk)
      SEARCH c IN ({kind} INDEX {index} FOR $target LIMIT {pool})
      SCORE AS score
    WITH c, score WHERE c.classification IN $allowed
    RETURN c.chunk_id AS id, c.document_id AS document_id, c.text AS text,
           c.classification AS classification, score
    ORDER BY score DESC, id LIMIT $k"""


def passages(kind: str, index: str, query, user_role: str, k: int):
    rows = fetch(
        PASSAGES.format(kind=kind, index=index, pool=POOL),
        target=query, allowed=ROLE_CLASSES[user_role], k=k,
    )
    return [
        RetrievalResult(
            row["id"], "chunk", row["text"], (row["document_id"],),
            row["classification"], row["score"],
        )
        for row in rows
    ]


def retrieve_vectors(question: str, user_role: str, k: int = 5):
    """The passages whose meaning is closest to the question."""
    vector = embed([question])[0]
    return passages("VECTOR", "chunk_embedding", vector, user_role, k)


def retrieve_keywords(question: str, user_role: str, k: int = 5):
    """The passages that share the question's words."""
    words = " ".join(re.findall(r"[A-Za-z0-9]+", question))
    return passages("FULLTEXT", "chunk_text", words, user_role, k)


def fuse(*rankings: list[RetrievalResult], k: int = 5, c: int = 60):
    """Reciprocal rank fusion: reward what ranks well in any list."""
    scores, found = defaultdict(float), {}
    for ranking in rankings:
        for rank, result in enumerate(ranking, start=1):
            scores[result.result_id] += 1 / (c + rank)
            found[result.result_id] = result
    best = sorted(scores, key=lambda rid: (-scores[rid], rid))[:k]
    return [replace(found[rid], score=scores[rid]) for rid in best]


def retrieve_passages(question: str, user_role: str, k: int = 5):
    """Hybrid search: vector and keyword results, fused."""
    return fuse(
        retrieve_vectors(question, user_role, POOL),
        retrieve_keywords(question, user_role, POOL),
        k=k,
    )


# ---------- graph retrieval ----------

ENTITY_ID = re.compile(r"\b(?:S|T|P|C|D|IN)\d\d\b")
GENERIC = {"service", "api", "the"}
REACH_CUES = {"upstream", "affected", "impact", "reach", "exposed", "breaks"}
HIDDEN = {"loaded_at", "embedding", "source_id", "content_hash"}
ENTITY = "Service|Team|Person|Customer|Incident|Document"
KEYS = ("service_id", "team_id", "person_id", "customer_id",
        "incident_id", "document_id")

NAMES = f"""
    MATCH (n:{ENTITY.replace('|Incident|Document', '')})
    RETURN labels(n)[0] AS label, n.name AS name,
           coalesce(n.aliases, []) AS aliases,
           coalesce(n.service_id, n.team_id, n.person_id,
                    n.customer_id) AS id"""
ABOUT = f"""
    MATCH (n:{ENTITY})
    WHERE $id IN [n.service_id, n.team_id, n.person_id, n.customer_id,
                  n.incident_id, n.document_id]
    OPTIONAL MATCH (owner:Person {{person_id: n.owner_id}})
    OPTIONAL MATCH (n)-[r]-(m:{ENTITY})
    RETURN labels(n)[0] AS label, properties(n) AS node, owner.name AS owner,
           type(r) AS relationship, startNode(r) = n AS outgoing,
           properties(r) AS details, properties(m) AS other"""
EDGES = """
    UNWIND range(0, size(relationships(p)) - 1) AS step
    WITH step, relationships(p)[step] AS r
    WITH step, r, startNode(r) AS a, endNode(r) AS b
    OPTIONAL MATCH (f:Fact {subject_id: a.service_id,
                            object_id: b.service_id})
                   -[:SUPPORTED_BY]->(c:Chunk)
    WHERE c.classification IN $allowed
    RETURN step, a.service_id AS source, a.name AS source_name,
           b.service_id AS target, b.name AS target_name,
           r.source_id AS source_id, collect(DISTINCT c.chunk_id) AS chunks
    ORDER BY step, source, target"""
PATH = """
    MATCH p = SHORTEST 1 (:Service {service_id: $a})
              -[:DEPENDS_ON]->+(:Service {service_id: $b})""" + EDGES
REACH = """
    MATCH p = (:Service)-[:DEPENDS_ON]->{1,4}(:Service {service_id: $id})
    """ + EDGES


def link_entities(question: str) -> tuple[list[str], list[str]]:
    """Return the entity IDs a question names, and any unclear words."""
    found = ENTITY_ID.findall(question)
    text = f" {normalize(ENTITY_ID.sub(' ', question))} "
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    names, words = {}, defaultdict(set)
    for row in fetch(NAMES):
        for name in [row["name"], *row["aliases"]]:
            names[normalize(name)] = row["id"]
        if row["label"] == "Service":
            for word in set(normalize(row["name"]).split()) - GENERIC:
                words[word].add(row["id"])
    for name in sorted(names, key=len, reverse=True):
        if f" {name} " in text:
            found.append(names[name])
            text = text.replace(f" {name} ", "  ")
    unclear = []
    for word in re.findall(r"(?<=[a-z,] )[A-Z][a-z]+", question):
        word = word.lower()
        if word in text.split() and len(words[word]) == 1:
            found.extend(words[word])
        elif word in text.split() and len(words[word]) > 1:
            unclear.append(word)
    return list(dict.fromkeys(found)), unclear


def own_id(properties: dict) -> str:
    return next(properties[key] for key in KEYS if key in properties)


def sources(properties: dict) -> list[str]:
    """The records and documents that stand behind a node."""
    ids = [properties.get("source_id"), properties.get("sla_document_id"),
           properties.get("report_document_id")]
    if "title" in properties:
        ids.append(properties["document_id"])
    return [value for value in ids if value]


def describe(properties: dict) -> str:
    """List a node's properties, with its name first."""
    shown = {k: v for k, v in properties.items()
             if k not in HIDDEN and k not in KEYS and v not in ("", [])}
    order = sorted(shown, key=lambda k: (k not in ("name", "title"), k))
    return ", ".join(f"{key}: {shown[key]}" for key in order)


def headline(properties: dict) -> str:
    keys = ("name", "title", "summary", "type", "status", "sla_tier",
            "severity", "date")
    return ", ".join(str(properties[k]) for k in keys if k in properties)


def allowed(properties: dict, user_role: str) -> bool:
    level = properties.get("classification", "Internal")
    return level in ROLE_CLASSES[user_role]


def fact(result_id: str, content: str, evidence: list[str], level="Internal"):
    ids = tuple(dict.fromkeys(item for item in evidence if item))
    return RetrievalResult(result_id, "graph_fact", content, ids, level, None)


def about(entity_id: str, user_role: str) -> list[RetrievalResult]:
    """The entity's own record and every relationship that touches it."""
    results = []
    for row in fetch(ABOUT, id=entity_id):
        node, other = row["node"], row["other"]
        if not allowed(node, user_role):
            return []
        if not results:
            owner = f" Owner: {row['owner']}." if row["owner"] else ""
            content = f"{row['label']} {entity_id}. {describe(node)}"
            results.append(fact(
                entity_id, content.rstrip(".") + "." + owner,
                sources(node), node.get("classification", "Internal"),
            ))
        if other is None or not allowed(other, user_role):
            continue
        other_id, details = own_id(other), row["details"]
        start, end = ((entity_id, other_id) if row["outgoing"]
                      else (other_id, entity_id))
        results.append(fact(
            f"{start}-{row['relationship']}-{end}",
            f"{start} {row['relationship']} {end}. "
            f"{other_id} is {headline(other)}. {describe(details)}".strip(),
            [details.get("source_id"), *sources(other)],
        ))
    return results[:1] + sorted(results[1:], key=lambda r: r.result_id)


def edges(query: str, user_role: str, **parameters):
    if "Internal" not in ROLE_CLASSES[user_role]:
        return []                       # catalog records are Internal
    rows = fetch(query, allowed=ROLE_CLASSES[user_role], **parameters)
    results = {}
    for row in rows:
        result_id = f"{row['source']}-DEPENDS_ON-{row['target']}"
        results.setdefault(result_id, fact(
            result_id,
            f"{row['source']} {row['source_name']} DEPENDS_ON "
            f"{row['target']} {row['target_name']}.",
            [row["source_id"], *sorted(row["chunks"])],
        ))
    return list(results.values())


def path(a: str, b: str, user_role: str) -> list[RetrievalResult]:
    """The shortest chain of dependencies between two services."""
    return (edges(PATH, user_role, a=a, b=b)
            or edges(PATH, user_role, a=b, b=a))


def reach(service_id: str, user_role: str) -> list[RetrievalResult]:
    """Every dependency that leads to a service within four hops."""
    return edges(REACH, user_role, id=service_id)


def retrieve_graph(question: str, user_role: str):
    """Facts about the entities a question names."""
    ids, _ = link_entities(question)
    services = [i for i in ids if i.startswith("S")]
    results = []
    if len(services) == 2:
        results += path(*services, user_role)
    elif len(services) == 1 and REACH_CUES & set(
            re.findall(r"[a-z]+", question.lower())):
        results += reach(services[0], user_role)
    for entity_id in ids:
        results += about(entity_id, user_role)
    unique = {}
    for result in results:
        unique.setdefault(result.result_id, result)
    return list(unique.values())


def retrieve_hybrid(question: str, user_role: str, k: int = 5):
    """Graph facts first, then the best passages."""
    return (retrieve_graph(question, user_role)
            + retrieve_passages(question, user_role, k))


def show(results: list[RetrievalResult]) -> None:
    for result in results:
        score = f"{result.score:.4f}" if result.score else ""
        sources_ = ", ".join(result.evidence_ids)
        print(f"{result.result_id:<20}{score:<8}[{sources_}]")
        first_line = result.content.split("\n")[0]
        lines = ([first_line] if result.kind == "chunk"
                 else textwrap.wrap(result.content, 74))
        for line in lines:
            print(f"    {line}")


def main() -> None:
    """python -m meridian.retrieval <method> "<question or Q01-Q24>" [role]"""
    import sys

    from meridian.evaluation import question_text

    method, asked, *rest = sys.argv[1:]
    question = question_text(asked)
    if question != asked:
        print(question)
    retrieve = globals()[f"retrieve_{method}"]
    show(retrieve(question, rest[0] if rest else "RL02"))


if __name__ == "__main__":
    main()
