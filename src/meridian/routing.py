"""Send each question only to the retrieval it needs."""
import re

from meridian.retrieval import (
    link_entities, retrieve_graph, retrieve_passages, show,
)
from meridian.text_to_cypher import (
    ask_model, asked_question, retrieve_cypher, scripted,
)

GUIDANCE = {"should", "can", "may", "must", "allowed", "runbook", "policy",
            "procedure", "approval", "wrong"}


def plan(question: str) -> list[str]:
    """Name the retrievals a question needs."""
    entities, _ = link_entities(question)
    words = set(re.findall(r"[a-z]+", question.lower()))
    routes = ["graph"] if entities else ["cypher", "passages"]
    if words & GUIDANCE and "passages" not in routes:
        routes.append("passages")
    return routes


def retrieve_routed(question: str, user_role: str, write=ask_model, k=5):
    """Run the planned retrievals. Fall back to passages if all are empty."""
    routes, results = plan(question), []
    if "graph" in routes:
        results += retrieve_graph(question, user_role)
    if "cypher" in routes:
        results += retrieve_cypher(question, user_role, write)
    if "passages" in routes or not results:
        results += retrieve_passages(question, user_role, k)
    return results


def main() -> None:
    """python -m meridian.routing "<question, ID or name>" [script]"""
    import sys

    asked, *script = sys.argv[1:]
    question = asked_question(asked, script)
    write = scripted(script[0]) if script else ask_model
    print(question)
    print(f"Route: {', '.join(plan(question))}")
    show(retrieve_routed(question, "RL02", write))


if __name__ == "__main__":
    main()
