"""Follow exposure on to the customers who enter through it (Section 8.6)."""
import re

from meridian import tools
from meridian.models import RetrievalResult
from meridian.retrieval import REACH_CUES

CUSTOMER = re.compile(r"\bcustomers?\b", re.IGNORECASE)


def entering(services: list[str], user_role: str) -> list[RetrievalResult]:
    """The facts that say which customers enter through these services."""
    return [result for service in services
            for result in tools.call("lookup", [service], user_role).results
            if result.result_id.endswith(f"-USES-{service}")]


def with_customers(retrieve):
    """A retriever that, when a question asks which customers a failure
    reaches, adds the customers of every service in the results' paths."""
    def wrapped(question: str, user_role: str) -> list[RetrievalResult]:
        results = retrieve(question, user_role)
        words = set(re.findall(r"[a-z]+", question.lower()))
        if not (CUSTOMER.search(question) and words & REACH_CUES):
            return results
        services = sorted({service for result in results
                           if "-DEPENDS_ON-" in result.result_id
                           for service in result.result_id.split(
                               "-DEPENDS_ON-")})
        have = {result.result_id for result in results}
        return results + [result for result in entering(services, user_role)
                          if result.result_id not in have]
    return wrapped
