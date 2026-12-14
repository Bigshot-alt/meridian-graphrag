"""Turn candidate claims into graph records the catalog agrees with."""
import csv
import json
import re
from dataclasses import asdict
from difflib import get_close_matches

from meridian.extraction import Candidate
from meridian.config import PROJECT_ROOT
from meridian.ingestion import (
    PROCESSED, SourceError, load_records, write_jsonl,
)
from meridian.models import GraphRecord

SERVICE_ID = re.compile(r"\bS\d\d\b")
DECISIONS = PROJECT_ROOT / "data" / "review" / "decisions.csv"


def normalize(name: str) -> str:
    name = re.sub(r"[-_]+", " ", name.casefold())
    return re.sub(r"^the ", "", " ".join(name.split()))


def load_catalog() -> tuple[dict[str, str], set[tuple[str, str]]]:
    """Return the name index and the dependency edges."""
    names, edges = {}, set()
    for row in load_records()["service_catalog"]:
        names[normalize(row["service_name"])] = row["service_id"]
        for needed in filter(None, row["dependency_ids"].split(";")):
            edges.add((row["service_id"], needed))
    return names, edges


def load_decisions() -> tuple[dict[str, str], set[str]]:
    """Return the names a reviewer has accepted and those rejected."""
    accepted, rejected = {}, set()
    if DECISIONS.exists():
        with DECISIONS.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                name = normalize(row["mention"])
                if row["decision"] == "accept":
                    accepted[name] = row["service_id"]
                elif row["decision"] == "reject":
                    rejected.add(name)
                else:
                    raise SourceError(f"Unknown decision for {name!r}")
    return accepted, rejected


def resolve(mention: str, names: dict[str, str]) -> str | None:
    """Return the one service a mention identifies, or None."""
    ids = set(SERVICE_ID.findall(mention))
    rest = normalize(SERVICE_ID.sub(" ", mention))
    if not ids:
        return names.get(rest)
    if len(ids) > 1:
        return None
    service_id = ids.pop()
    known = service_id in names.values()
    agrees = not rest or names.get(rest) == service_id
    return service_id if known and agrees else None


def suggestions(mention: str, names: dict[str, str]) -> list[str]:
    close = get_close_matches(
        normalize(mention), list(names), n=3, cutoff=0.6
    )
    return sorted({names[name] for name in close})


def resolve_candidates(candidates: list[Candidate]):
    names, edges = load_catalog()
    accepted, rejected = load_decisions()
    for name, service_id in accepted.items():
        known = service_id in names.values()
        if not known or names.get(name, service_id) != service_id:
            raise SourceError(f"{name!r} cannot be accepted as {service_id}")
    names.update(accepted)
    aliases, review, support = [], [], {}

    def hold(candidate: Candidate, reason: str, **extra) -> None:
        review.append({**asdict(candidate), "reason": reason, **extra})

    for item in candidates:
        if item.kind != "ALIAS_OF":
            continue
        target = resolve(item.object, names)
        current = resolve(item.subject, names)
        if normalize(item.subject) in rejected:
            hold(item, "name rejected by a reviewer")
        elif target is None:
            hold(item, "alias points to no known service")
        elif current not in (None, target):
            hold(item, f"name already belongs to {current}")
        else:
            names[normalize(item.subject)] = target
            aliases.append({
                "alias": item.subject,
                "service_id": target,
                "document_id": item.document_id,
                "chunk_id": item.chunk_id,
            })

    for item in candidates:
        if item.kind != "DEPENDS_ON":
            continue
        source = resolve(item.subject, names)
        target = resolve(item.object, names)
        if source is None or target is None:
            mention = item.subject if source is None else item.object
            if normalize(mention) in rejected:
                hold(item, "name rejected by a reviewer", mention=mention)
            else:
                hold(
                    item, "name does not identify one service",
                    mention=mention,
                    suggestions=suggestions(mention, names),
                )
        elif (source, target) in edges:
            key = (source, target, item.document_id)
            support.setdefault(key, set()).add(item.chunk_id)
        elif (target, source) in edges:
            hold(item, "direction is the reverse of the catalog")
        else:
            hold(item, "dependency is not in the catalog")

    records = [
        GraphRecord(source, "DEPENDS_ON", target, document_id,
                    tuple(sorted(chunk_ids)))
        for (source, target, document_id), chunk_ids
        in sorted(support.items())
    ]
    return records, aliases, review


def main() -> None:
    path = PROCESSED / "candidates.jsonl"
    with path.open(encoding="utf-8") as file:
        candidates = [Candidate(**json.loads(line)) for line in file]
    records, aliases, review = resolve_candidates(candidates)
    write_jsonl(
        PROCESSED / "graph_records.jsonl",
        [asdict(record) for record in records],
    )
    write_jsonl(PROCESSED / "aliases.jsonl", aliases)
    write_jsonl(PROCESSED / "resolution_review.jsonl", review)
    covered = {(r.subject_id, r.object_id) for r in records}
    total = len(load_catalog()[1])
    print(f"Candidate claims: {len(candidates)}")
    print(f"Aliases registered: {len(aliases)}")
    print(f"Graph records: {len(records)}")
    print(f"Catalog dependencies with evidence: {len(covered)} of {total}")
    print(f"Sent to review: {len(review)}")


if __name__ == "__main__":
    main()
