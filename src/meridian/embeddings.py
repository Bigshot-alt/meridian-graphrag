"""Give every passage an embedding, and reuse the ones that are current."""
import json
from functools import cache

from meridian.config import setting
from meridian.ingestion import PROCESSED, content_hash, load_documents

STORE = PROCESSED / "embeddings.json"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
INDEXES = (
    "CREATE VECTOR INDEX chunk_embedding IF NOT EXISTS "
    "FOR (c:Chunk) ON c.embedding "
    "OPTIONS {indexConfig: {`vector.dimensions`: 384, "
    "`vector.similarity_function`: 'cosine'}}",
    "CREATE FULLTEXT INDEX chunk_text IF NOT EXISTS "
    "FOR (c:Chunk) ON EACH [c.text]",
    "CALL db.awaitIndexes(120)",
)


@cache
def model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(setting("EMBEDDING_MODEL", DEFAULT_MODEL))


def embed(texts: list[str]) -> list[list[float]]:
    """Turn each text into a vector of length 1."""
    return model().encode(texts, normalize_embeddings=True).tolist()


def key(text: str) -> str:
    return content_hash(setting("EMBEDDING_MODEL", DEFAULT_MODEL) + text)


def stored() -> dict[str, list[float]]:
    if not STORE.exists():
        return {}
    return json.loads(STORE.read_text(encoding="utf-8"))


def load_vectors() -> dict[str, list[float]]:
    """Return the vector of every passage that has a current one."""
    vectors = stored()
    return {
        chunk.chunk_id: vectors[key(chunk.text)]
        for chunk in load_documents()
        if key(chunk.text) in vectors
    }


def main() -> None:
    from meridian.graph import build_graph, fetch

    chunks, vectors = load_documents(), stored()
    new = [chunk for chunk in chunks if key(chunk.text) not in vectors]
    for chunk, vector in zip(new, embed([c.text for c in new]) if new else []):
        vectors[key(chunk.text)] = vector
    current = {key(chunk.text) for chunk in chunks}
    PROCESSED.mkdir(parents=True, exist_ok=True)
    STORE.write_text(
        json.dumps({k: v for k, v in vectors.items() if k in current}),
        encoding="utf-8",
    )
    build_graph()
    for statement in INDEXES:
        fetch(statement)
    print(f"Passages: {len(chunks)}")
    print(f"Embedded now: {len(new)}")
    print(f"Reused: {len(chunks) - len(new)}")


if __name__ == "__main__":
    main()
