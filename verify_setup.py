"""Check that the Meridian development environment is ready."""
import sys
import uuid

from meridian.config import model_provider, required_setting, setting

results: list[bool] = []


def report(name: str, passed: bool, detail: str) -> None:
    results.append(passed)
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}: {detail}")


def short(error: Exception) -> str:
    lines = str(error).strip().splitlines()
    detail = lines[0] if lines else "no details"
    return f"{type(error).__name__}: {detail}"


def check_database() -> None:
    from neo4j import GraphDatabase

    try:
        driver = GraphDatabase.driver(
            required_setting("NEO4J_URI"),
            auth=(
                required_setting("NEO4J_USER"),
                required_setting("NEO4J_PASSWORD"),
            ),
        )
    except Exception as error:
        report("Database connection", False, short(error))
        report("Database write/delete", False, "skipped")
        return

    database = setting("NEO4J_DATABASE", "neo4j")
    check_id = str(uuid.uuid4())
    with driver:
        try:
            driver.verify_connectivity()
        except Exception as error:
            report("Database connection", False, short(error))
            report("Database write/delete", False, "skipped")
            return
        report(
            "Database connection", True, "connection established"
        )
        try:
            driver.execute_query(
                "CREATE (n:SetupCheck {check_id: $check_id})",
                check_id=check_id,
                database_=database,
            )
            records, _, _ = driver.execute_query(
                "MATCH (n:SetupCheck {check_id: $check_id}) "
                "DELETE n RETURN count(*) AS deleted",
                check_id=check_id,
                database_=database,
            )
            deleted = records[0]["deleted"]
            report(
                "Database write/delete",
                deleted == 1,
                "test node created and deleted",
            )
        except Exception as error:
            report("Database write/delete", False, short(error))


def check_embedding() -> None:
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(
            setting(
                "EMBEDDING_MODEL",
                "sentence-transformers/all-MiniLM-L6-v2",
            )
        )
        vector = model.encode("Inventory API recovery")
        report(
            "Embedding call",
            len(vector) == 384,
            f"vector length = {len(vector)}",
        )
    except Exception as error:
        report("Embedding call", False, short(error))


def check_model() -> None:
    prompt = "Reply with the single word: ready"
    try:
        provider = model_provider()
        model = required_setting("LLM_MODEL")
        if provider == "openai":
            from openai import OpenAI

            client = OpenAI(
                api_key=required_setting("OPENAI_API_KEY"),
                timeout=30.0,
                max_retries=0,
            )
            response = client.responses.create(
                model=model, input=prompt
            )
            text = response.output_text
        else:
            from ollama import Client

            client = Client(
                host=setting(
                    "OLLAMA_HOST", "http://localhost:11434"
                )
            )
            response = client.chat(
                model=model,
                messages=[{"role": "user", "content": prompt}],
            )
            text = response.message.content
        report(
            "Model call",
            bool(text and text.strip()),
            f"{provider} response received",
        )
    except Exception as error:
        report("Model call", False, short(error))


if __name__ == "__main__":
    check_database()
    check_embedding()
    check_model()
    passed = all(results)
    print(f"OVERALL: {'PASS' if passed else 'FAIL'}")
    sys.exit(0 if passed else 1)
