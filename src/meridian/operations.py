"""A stand-in for the platform that runs Meridian's services.

It keeps its state in a file, so that separate commands see the same
platform. A real adapter would call the platform's own API with the
platform's own credentials, and the platform would apply the same rules.
"""
import csv
import json
from pathlib import Path

from meridian.config import PROJECT_ROOT

STATE = PROJECT_ROOT / "runs" / "platform.json"
CATALOG = PROJECT_ROOT / "data" / "records" / "service_catalog.csv"
BROKEN = ("S09",)                       # needs a restart to recover
FAILING = ("S09", "S08", "S04")         # failing when the outage starts
APPROVERS = ("P06",)                    # the platform's own list
FIELDS = ("run", "action", "target", "requester", "approver")


class Unreachable(ConnectionError):
    """No reply. The request may or may not have been carried out."""


def outage() -> dict:
    """The platform at the start of a new Inventory API outage."""
    with CATALOG.open(encoding="utf-8") as file:
        needs = {row["service_id"]: [s for s in row["dependency_ids"]
                                     .split(";") if s]
                 for row in csv.DictReader(file)}
    health = {s: "down" if s in FAILING else "up" for s in needs}
    return {"health": health, "needs": needs, "broken": list(BROKEN),
            "done": [], "log": []}


def recover(state: dict) -> None:
    """A service that failed only because of a dependency comes back
    when every service it needs is up again."""
    changed = True
    while changed:
        changed = False
        for service, status in state["health"].items():
            if (status == "down" and service not in state["broken"]
                    and all(state["health"][s] == "up"
                            for s in state["needs"][service])):
                state["health"][service] = "up"
                changed = True


def refusal(state: dict, target: str, approval: dict | None) -> str:
    """Why the platform will not restart the target, or "" if it will."""
    if target not in state["health"]:
        return f"There is no service {target}."
    if not approval or approval.get("approved") is not True:
        return "No approval was given."
    if any(not approval.get(field) for field in FIELDS):
        return "The approval record is incomplete."
    if (approval["action"], approval["target"]) != ("restart", target):
        return "The approval is for a different action."
    if approval["approver"] not in APPROVERS:
        return f"{approval['approver']} may not approve production actions."
    if approval["approver"] == approval["requester"]:
        return "No one may approve their own request."
    return ""


class Platform:
    def __init__(self, path: Path = STATE):
        self.path = path

    def load(self) -> dict:
        if not self.path.exists():
            self.save(outage())
        return json.loads(self.path.read_text(encoding="utf-8"))

    def save(self, state: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(state, indent=1), encoding="utf-8")

    def health(self) -> dict[str, str]:
        return self.load()["health"]

    def restart(self, target: str, approval: dict | None) -> tuple[str, str]:
        """Restart one service. Returns a status and a message."""
        state = self.load()
        key = [(approval or {}).get(f) or "-" for f in ("run", "target")]
        reason = refusal(state, target, approval)
        if reason:
            status = "refused"
        elif key in state["done"]:
            status, reason = "repeated", "This approval was already used."
        else:
            if target in state["broken"]:
                state["broken"].remove(target)
            needs = state["needs"][target]
            if all(state["health"][s] == "up" for s in needs):
                state["health"][target] = "up"
            recover(state)
            state["done"].append(key)
            status, reason = "done", f"{target} was restarted."
        state["log"].append({"call": "restart", "target": target,
                             "run": key[0], "status": status})
        self.save(state)
        return status, reason


def main() -> None:
    """python -m meridian.operations <status | restart SERVICE | reset>"""
    import sys

    command, *rest = sys.argv[1:] or ["status"]
    platform = Platform()
    if command == "reset":
        platform.save(outage())
        print("The platform is back at the start of the outage.")
    elif command == "restart":
        status, message = platform.restart(rest[0], None)
        print(f"{status}: {message}")
    else:
        health = platform.health()
        for state in ("down", "up"):
            print(f"{state:<5}", " ".join(s for s in health
                                          if health[s] == state) or "-")
        for entry in platform.load()["log"]:
            run = "no run" if entry["run"] == "-" else entry["run"]
            print(f"log   restart {entry['target']} ({run}): "
                  f"{entry['status']}")


if __name__ == "__main__":
    main()
