"""Measure retrieval: how much of the reference evidence was found?"""
import json

from meridian.config import PROJECT_ROOT
from meridian.models import RetrievalResult

QUESTIONS = PROJECT_ROOT / "data" / "evaluation" / "questions.json"


def question_text(text: str) -> str:
    """Turn an ID such as Q03 into its question. Other text is returned."""
    for question in json.loads(QUESTIONS.read_text(encoding="utf-8")):
        if question["id"] == text:
            return question["question"]
    return text


def evidence(results: list[RetrievalResult]) -> set[str]:
    """The record and document IDs that stand behind a set of results."""
    ids = {item for result in results for item in result.evidence_ids}
    return {item.split("-C")[0] for item in ids}


def run_evaluation(retrieve, user_role: str = "RL02") -> dict[str, dict]:
    """Run every evaluation question through one retriever."""
    table = {}
    for question in json.loads(QUESTIONS.read_text(encoding="utf-8")):
        results = retrieve(question["question"], user_role)
        needed = set(question["evidence_ids"])
        row = table.setdefault(
            question["type"], {"needed": 0, "found": 0, "returned": 0}
        )
        row["needed"] += len(needed)
        row["found"] += len(needed & evidence(results))
        row["returned"] += len(results)
    return table


def main() -> None:
    """python -m meridian.evaluation [column ...] [scripted queries file]"""
    import sys
    from functools import partial

    from meridian import retrieval, routing, text_to_cypher

    names = [arg for arg in sys.argv[1:] if not arg.endswith(".json")]
    script = [arg for arg in sys.argv[1:] if arg.endswith(".json")]
    write = (text_to_cypher.scripted(script[0]) if script
             else text_to_cypher.ask_model)
    columns = {
        "Vectors": retrieval.retrieve_vectors,
        "Keywords": retrieval.retrieve_keywords,
        "Passages": retrieval.retrieve_passages,
        "Graph": retrieval.retrieve_graph,
        "Hybrid": retrieval.retrieve_hybrid,
        "Routed": partial(routing.retrieve_routed, write=write),
    }
    print_table({name: columns[name] for name in names or list(columns)[:5]})


def print_table(columns: dict) -> None:
    """Print one scoreboard column for each retriever."""
    tables = {name: run_evaluation(retrieve)
              for name, retrieve in columns.items()}
    first = next(iter(tables.values()))
    print(f"{'Question type':<22}{'Needed':>7}" +
          "".join(f"{name:>10}" for name in columns))
    for kind, row in first.items():
        print(f"{kind:<22}{row['needed']:>7}" + "".join(
            f"{tables[name][kind]['found']:>10}" for name in columns))
    needed = sum(row["needed"] for row in first.values())
    for label, field, start in (("Total found", "found", needed),
                                ("Results returned", "returned", "")):
        print(f"{label:<22}{start:>7}" + "".join(
            f"{sum(r[field] for r in tables[name].values()):>10}"
            for name in columns))


if __name__ == "__main__":
    main()
