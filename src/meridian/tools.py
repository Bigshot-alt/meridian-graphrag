"""The tools an agent may call. Each wraps retrieval code we already trust."""
import re
from dataclasses import dataclass
from typing import Callable

from neo4j.exceptions import DriverError, Neo4jError

from meridian import retrieval
from meridian.graph import fetch
from meridian.models import RetrievalResult
from meridian.retrieval import ROLE_CLASSES

DOCUMENT = """
    MATCH (c:Chunk {document_id: $document})
    WHERE c.classification IN $allowed
    RETURN c.chunk_id AS id, c.text AS text,
           c.classification AS classification
    ORDER BY id"""
ANY = r"(?:S|T|P|C|D|IN)\d\d"
SERVICE = r"S\d\d"


@dataclass(frozen=True)
class Tool:
    description: str                 # what the model reads when it chooses
    arguments: dict[str, str]        # each argument, and the pattern it fits
    run: Callable[..., list[RetrievalResult]]
    must_find: bool = False          # is an empty result an error?


@dataclass(frozen=True)
class Outcome:
    status: str                      # "ok", or the code of an error
    results: tuple[RetrievalResult, ...] = ()
    message: str = ""


def read(document: str, user_role: str) -> list[RetrievalResult]:
    """Every passage of one document that the role may read, in order."""
    rows = fetch(DOCUMENT, document=document, allowed=ROLE_CLASSES[user_role])
    return [RetrievalResult(row["id"], "chunk", row["text"], (document,),
                            row["classification"], 0.0) for row in rows]


TOOLS = {
    "lookup": Tool(
        "Facts about one service, team, person, customer, incident or "
        "document, with its direct relationships. Use it when you know the "
        "ID. It returns facts, not the text of documents.",
        {"id": ANY}, retrieval.about, must_find=True),
    "path": Tool(
        "The shortest recorded chain of dependencies from one service to "
        "another. Use it to show how two services are connected.",
        {"from_service": SERVICE, "to_service": SERVICE}, retrieval.path),
    "reach": Tool(
        "Every service that depends on a service, directly or through "
        "others, up to four steps. Use it to see what a failure could "
        "affect. It shows exposure. It does not show that anything failed.",
        {"service": SERVICE}, retrieval.reach),
    "search": Tool(
        "The five passages that best match a phrase. Use it when you do not "
        "know which document holds what you need. Do not use it to work out "
        "how services depend on each other.",
        {"phrase": r".{3,200}"}, retrieval.retrieve_passages),
    "read": Tool(
        "Every passage of one document, in order. Use it when a fact names "
        "a document whose text you have not seen.",
        {"document": r"D\d\d"}, read, must_find=True),
}


def catalog() -> str:
    """The tools as the model sees them."""
    return "\n".join(
        f"- {name}({', '.join(tool.arguments)}): {tool.description}"
        for name, tool in TOOLS.items()
    )


def call(name: str, arguments: list[str], user_role: str) -> Outcome:
    """Run one tool for one role. The role never comes from the model."""
    tool = TOOLS.get(name)
    if tool is None:
        return Outcome("UNKNOWN_TOOL",
                       message=f"There is no tool named {name}.")
    fits = len(arguments) == len(tool.arguments) and all(
        isinstance(given, str) and re.fullmatch(pattern, given)
        for given, pattern in zip(arguments, tool.arguments.values())
    )
    if not fits:
        return Outcome("INVALID_ARGUMENT", message=(
            f"{name} takes {len(tool.arguments)} argument(s): "
            f"{', '.join(tool.arguments)}."))
    try:
        results = tool.run(*arguments, user_role)
    except (Neo4jError, DriverError) as error:
        return Outcome("UNAVAILABLE", message=(
            f"The database did not answer: {type(error).__name__}."))
    if not results and tool.must_find:
        return Outcome("NOT_FOUND", message=(
            "Nothing with that ID can be read in this role."))
    return Outcome("ok", tuple(results))


def main() -> None:
    """python -m meridian.tools <tool> <argument ...> [role]"""
    import sys
    import textwrap

    name, *arguments = sys.argv[1:]
    role = "RL02"
    if arguments and re.fullmatch(r"RL\d\d", arguments[-1]):
        role = arguments.pop()
    outcome = call(name, arguments, role)
    print(f"{outcome.status}: {len(outcome.results)} result(s)"
          + (f". {outcome.message}" if outcome.message else ""))
    for result in outcome.results:
        print(f"{result.result_id:<28}[{', '.join(result.evidence_ids)}]")
        for line in result.content.split("\n"):
            print(textwrap.fill(line, 74, initial_indent="    ",
                                subsequent_indent="    "))


if __name__ == "__main__":
    main()
