"""Assemble retrieved results into the evidence an answer may use."""
from dataclasses import dataclass, replace

from meridian.embeddings import embed
from meridian.graph import fetch
from meridian.models import RetrievalResult
from meridian.resolution import normalize
from meridian.retrieval import NAMES, ROLE_CLASSES

READ = 2
CITED = """
    MATCH (c:Chunk)
    WHERE c.document_id IN $documents AND c.classification IN $allowed
    RETURN c.chunk_id AS id, c.document_id AS document_id, c.text AS text,
           c.classification AS classification,
           vector.similarity.cosine(c.embedding, $target) AS score
    ORDER BY score DESC, id LIMIT $k"""
STANDING = """
    MATCH (d:Document)
    WHERE d.document_id IN $documents AND d.classification IN $allowed
    OPTIONAL MATCH (newer:Document)-[:SUPERSEDES]->(d)
    RETURN d.document_id AS id, d.title AS title, d.type AS type,
           d.status AS status, toString(d.published_at) AS published,
           newer.document_id AS superseded_by"""


@dataclass(frozen=True)
class Item:
    number: int
    result: RetrievalResult
    label: str
    superseded: bool

    @property
    def text(self) -> str:
        """Everything a claim that cites this item may rely on."""
        sources = " ".join(self.result.evidence_ids)
        return f"{self.label}\n{self.result.content}\n{sources}"


@dataclass(frozen=True)
class Packet:
    question: str
    items: tuple[Item, ...]
    documents: dict[str, dict]
    unread: tuple[str, ...]
    names: dict[str, str]


def read(results: list[RetrievalResult]) -> set[str]:
    """The documents that are present as passages."""
    return {r.evidence_ids[0] for r in results if r.kind == "chunk"}


def named(results: list[RetrievalResult]) -> set[str]:
    """The documents that facts point to, whether or not they were read."""
    return {source.split("-C")[0]
            for r in results if r.kind == "graph_fact"
            for source in r.evidence_ids if source.startswith("D")}


def read_cited(question: str, results: list[RetrievalResult],
               user_role: str, k: int = READ) -> list[RetrievalResult]:
    """The best passages of the documents that were named and not read."""
    unread = sorted(named(results) - read(results))
    if not unread:
        return []
    rows = fetch(CITED, documents=unread, target=embed([question])[0],
                 allowed=ROLE_CLASSES[user_role], k=k)
    return [
        RetrievalResult(row["id"], "chunk", row["text"],
                        (row["document_id"],), row["classification"],
                        row["score"])
        for row in rows
    ]


def describe(result: RetrievalResult, documents: dict[str, dict]) -> str:
    """Say what an item is, using only what the graph knows about it."""
    if result.kind == "graph_fact":
        return f"fact from {', '.join(result.evidence_ids) or 'the graph'}"
    doc = documents[result.evidence_ids[0]]
    standing = (f"superseded by {doc['superseded_by']}"
                if doc["status"] == "Superseded" else doc["status"].lower())
    return (f"passage {result.result_id} of {doc['id']} \"{doc['title']}\" "
            f"({doc['type']}, published {doc['published']}, {standing})")


def standing_of(documents: set[str], allowed: list[str]) -> dict[str, dict]:
    """What the graph records about each document: type, date, status."""
    if not documents:
        return {}
    rows = fetch(STANDING, documents=sorted(documents), allowed=allowed)
    return {row["id"]: row for row in rows}


def assemble(question: str, results: list[RetrievalResult],
             user_role: str) -> Packet:
    """Check, complete, label and number the evidence for one question."""
    allowed = ROLE_CLASSES[user_role]
    unique = {r.result_id: r for r in results if r.classification in allowed}
    kept = list(unique.values())
    kept += read_cited(question, kept, user_role)
    documents = standing_of(read(kept) | named(kept), allowed)
    items = []
    for number, result in enumerate(kept, start=1):
        old = (result.kind == "chunk" and
               documents[result.evidence_ids[0]]["status"] == "Superseded")
        items.append(Item(number, result, describe(result, documents), old))
    unread = tuple(sorted(named(kept) - read(kept)))
    return Packet(question, tuple(items), documents, unread,
                  known_names() if items else {})


def candidates(words: list[str]) -> list[str]:
    """The services whose names contain a word the question left unclear."""
    return sorted(
        f"{row['id']} {row['name']}" for row in fetch(NAMES)
        if row["label"] == "Service"
        and set(normalize(row["name"]).split()) & set(words)
    )


def known_names() -> dict[str, str]:
    """Every name and alias the graph knows, with the ID it belongs to."""
    names = {}
    for row in fetch(NAMES):
        for name in [row["name"], *row["aliases"]]:
            names[normalize(name)] = row["id"]
    return names


def packet_text(packet: Packet) -> str:
    """The evidence as the model sees it: numbered and labelled."""
    blocks = [f"[E{item.number}] {item.label}\n{item.result.content}"
              for item in packet.items]
    return "\n\n".join(blocks)


def strictly(retrieve):
    """Count a document only when one of its passages is returned."""
    def wrapped(question: str, user_role: str) -> list[RetrievalResult]:
        return [
            result if result.kind == "chunk" else replace(
                result, evidence_ids=tuple(
                    i for i in result.evidence_ids if not i.startswith("D")))
            for result in retrieve(question, user_role)
        ]
    return wrapped


def retrieve_assembled(question: str, user_role: str, retrieve):
    """A retriever whose results are the assembled evidence."""
    packet = assemble(question, retrieve(question, user_role), user_role)
    return [item.result for item in packet.items]


def main() -> None:
    """python -m meridian.evidence <scoreboard, question or ID> [script]"""
    import sys
    import textwrap
    from functools import partial

    from meridian import evaluation, retrieval
    from meridian.routing import retrieve_routed
    from meridian.text_to_cypher import ask_model, asked_question, scripted

    asked, *script = sys.argv[1:]
    routed = partial(retrieve_routed,
                     write=scripted(script[0]) if script else ask_model)
    if asked == "scoreboard":
        evaluation.print_table({
            "Hybrid": strictly(retrieval.retrieve_hybrid),
            "Routed": strictly(routed),
            "Assembled": strictly(
                partial(retrieve_assembled, retrieve=routed)),
        })
        return
    question = asked_question(asked, script)
    packet = assemble(question, routed(question, "RL02"), "RL02")
    print(question)
    for line in packet_text(packet).split("\n"):
        print(textwrap.fill(line, 78, subsequent_indent="    "))
    if packet.unread:
        print(f"\nNamed by the facts and not read: {', '.join(packet.unread)}")


if __name__ == "__main__":
    main()
