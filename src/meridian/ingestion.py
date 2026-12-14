"""Prepare Meridian's documents and structured records."""
import csv
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from meridian.config import PROJECT_ROOT
from meridian.models import DocumentChunk

DOCUMENTS = PROJECT_ROOT / "data" / "documents"
RECORDS = PROJECT_ROOT / "data" / "records"
PROCESSED = PROJECT_ROOT / "data" / "processed"

MAX_CHUNK = 1200
CLASSES = ("Public", "Internal", "Confidential", "Restricted")
REQUIRED = (
    "Document ID", "Type", "Owner",
    "Published", "Classification", "Status",
)
TABLES = {
    "service_catalog": "SC",
    "incidents": "IR",
    "customers": "CU",
    "on_call": "OC",
}


class SourceError(ValueError):
    """A source file cannot be accepted as it is."""


@dataclass(frozen=True)
class SourceDocument:
    document_id: str
    title: str
    metadata: dict[str, str]
    body: str
    content_hash: str


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        raise SourceError(
            f"{path.name} is not valid UTF-8. Convert the file "
            "and check the result before running again."
        ) from error


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace(" ", " ")
    lines = []
    for line in text.split("\n"):
        line = line.rstrip()
        if not line.startswith("|"):
            line = re.sub(r"[ \t]+", " ", line)
        lines.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def parse_document(path: Path) -> SourceDocument:
    text = clean_text(read_text(path))
    head, _, body = text.partition("\n## ")
    lines = head.split("\n")
    if not lines[0].startswith("# "):
        raise SourceError(f"{path.name} has no title line")
    metadata = dict(
        re.findall(r"^([A-Z][A-Za-z ]+): (.+)$", head, flags=re.M)
    )
    missing = [key for key in REQUIRED if key not in metadata]
    if missing:
        raise SourceError(f"{path.name} is missing {missing}")
    if metadata["Document ID"] != path.stem:
        raise SourceError(f"{path.name} claims {metadata['Document ID']}")
    if metadata["Classification"] not in CLASSES:
        raise SourceError(f"{path.name} has an unknown classification")
    body = "## " + body if body else ""
    return SourceDocument(
        document_id=path.stem,
        title=lines[0][2:].strip(),
        metadata=metadata,
        body=body,
        content_hash=content_hash(body),
    )


def split_long(block: str) -> list[str]:
    if len(block) <= MAX_CHUNK or block.startswith("|"):
        return [block]
    parts, current = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", block):
        if len(sentence) > MAX_CHUNK:
            raise SourceError("A sentence is too long to chunk safely")
        if current and len(current) + len(sentence) + 1 > MAX_CHUNK:
            parts.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    return parts + [current]


def chunk_document(doc: SourceDocument) -> list[DocumentChunk]:
    chunks, heading = [], ""
    for block in doc.body.split("\n\n"):
        if block.startswith("## "):
            heading = block[3:].strip()
            continue
        for part in split_long(block):
            index = len(chunks)
            chunks.append(DocumentChunk(
                chunk_id=f"{doc.document_id}-C{index + 1:03d}",
                document_id=doc.document_id,
                text=f"{doc.title} / {heading}\n{part}",
                classification=doc.metadata["Classification"],
                chunk_index=index,
            ))
    return chunks


def load_source_documents() -> list[SourceDocument]:
    docs = [parse_document(p) for p in sorted(DOCUMENTS.glob("*.md"))]
    seen: dict[str, str] = {}
    for doc in docs:
        if doc.content_hash in seen:
            print(
                f"Note: {doc.document_id} has the same content "
                f"as {seen[doc.content_hash]}"
            )
        seen.setdefault(doc.content_hash, doc.document_id)
    return docs


def load_documents() -> list[DocumentChunk]:
    return [
        chunk
        for doc in load_source_documents()
        for chunk in chunk_document(doc)
    ]


def load_records() -> dict[str, list[dict[str, str]]]:
    tables, problems = {}, []
    for name, prefix in TABLES.items():
        path = RECORDS / f"{name}.csv"
        with path.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
        ids = [row.get("record_id", "") for row in rows]
        if len(set(ids)) != len(ids):
            problems.append(f"{name}: duplicate record IDs")
        problems += [
            f"{name}: bad record ID {record_id!r}"
            for record_id in ids
            if not re.fullmatch(prefix + r"\d{2}", record_id)
        ]
        tables[name] = rows
    services = {row["service_id"] for row in tables["service_catalog"]}
    for row in tables["service_catalog"]:
        for dep in filter(None, row["dependency_ids"].split(";")):
            if dep not in services:
                problems.append(f"{row['record_id']}: unknown {dep}")
    for row in tables["customers"]:
        if row["entry_service_id"] not in services:
            problems.append(f"{row['record_id']}: unknown entry service")
    for row in tables["incidents"]:
        if row["origin_service_id"] not in services:
            problems.append(f"{row['record_id']}: unknown origin service")
    if problems:
        raise SourceError("; ".join(problems))
    return tables


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    documents = load_source_documents()
    chunks = [c for doc in documents for c in chunk_document(doc)]
    tables = load_records()
    records = [
        {"table": name, **row}
        for name, rows in tables.items()
        for row in rows
    ]
    PROCESSED.mkdir(parents=True, exist_ok=True)
    write_jsonl(PROCESSED / "chunks.jsonl", [
        {**asdict(chunk), "content_hash": content_hash(chunk.text)}
        for chunk in chunks
    ])
    write_jsonl(PROCESSED / "records.jsonl", records)
    print(f"Documents: {len(documents)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Structured records: {len(records)}")
    print("Preparation complete")


if __name__ == "__main__":
    main()
