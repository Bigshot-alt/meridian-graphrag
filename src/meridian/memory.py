"""Remember what a conversation is about. Never what is true."""
import re
import time
from dataclasses import dataclass, field

from meridian.answers import Answer
from meridian.graph import fetch
from meridian.retrieval import NAMES, link_entities

MAX_AGE = 30 * 60                      # seconds without a question
PRONOUN = re.compile(r"\b(it|its)\b", re.IGNORECASE)


@dataclass
class Session:
    user_id: str
    focus: str = ""                    # the one entity last asked about
    turns: list = field(default_factory=list)     # (question, status)
    touched: float = 0.0


class Memory:
    """Sessions held in this process. Chapter 11 moves them to a store."""

    def __init__(self, clock=time.monotonic):
        self.sessions: dict[str, Session] = {}
        self.clock = clock

    def session(self, session_id: str, user_id: str) -> Session:
        """The user's own, unexpired session, or a new empty one."""
        found = self.sessions.get(session_id)
        expired = found and self.clock() - found.touched > MAX_AGE
        if not found or expired or found.user_id != user_id:
            found = self.sessions[session_id] = Session(user_id)
        found.touched = self.clock()
        return found

    def resolve(self, session: Session, question: str) -> tuple[str, str]:
        """Return the question with "it" filled in, or what to ask back."""
        entities, _ = link_entities(question)
        if entities or not PRONOUN.search(question):
            return question, ""
        if not session.focus:
            return question, 'What does "it" refer to? Please name it.'
        names = {row["id"]: row["name"] for row in fetch(NAMES)}
        name = f"the {names[session.focus]}"
        return PRONOUN.sub(
            lambda found: name + ("'s" if found[0].lower() == "its" else ""),
            question), ""

    def remember(self, session: Session, question: str, status: str) -> None:
        """Keep the question and its outcome. No evidence, no answer."""
        entities, _ = link_entities(question)
        if len(entities) == 1:
            session.focus = entities[0]
        session.turns.append((question, status))


def ask(memory: Memory, session_id: str, user_id: str, question: str,
        user_role: str, run) -> tuple[str, Answer]:
    """One turn of a conversation. `run` is the agent, or the pipeline."""
    session = memory.session(session_id, user_id)
    resolved, ask_back = memory.resolve(session, question)
    if ask_back:
        answer = Answer(question, "clarify", missing=(ask_back,))
    else:
        answer = run(resolved, user_role)
    memory.remember(session, resolved, answer.status)
    return resolved, answer


def main() -> None:
    """python -m meridian.memory <question> [<question> ...] [script]"""
    import sys
    import textwrap
    from functools import partial

    from meridian import agent, answers, text_to_cypher
    from meridian.routing import retrieve_routed

    script = [arg for arg in sys.argv[1:] if arg.endswith(".json")]
    asked = [arg for arg in sys.argv[1:] if not arg.endswith(".json")]
    if script:
        plan, write = (agent.scripted_planner(script[0]),
                       answers.scripted(script[0]))
        retrieve = partial(retrieve_routed,
                           write=text_to_cypher.scripted(script[0]))
    else:
        plan, write, retrieve = (agent.ask_planner, answers.ask_model,
                                 retrieve_routed)

    def run(question: str, user_role: str) -> Answer:
        return agent.investigate(question, user_role, plan, write,
                                 retrieve)["answer"]

    memory = Memory()
    for turn, item in enumerate(asked, start=1):
        question = text_to_cypher.asked_question(item, script)
        resolved, answer = ask(memory, "demo", "P02", question, "RL02", run)
        print(f"Turn {turn}: {question}")
        if resolved != question:
            print(f"Understood as: {resolved}")
        for line in answers.render(answer).split("\n")[1:]:
            print(textwrap.fill(line, 78, subsequent_indent="  "))


if __name__ == "__main__":
    main()
