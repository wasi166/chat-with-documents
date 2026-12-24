"""The sample documents, demo users, teams and restricted documents (Step 10).

Run (from the project root):  python -m rag.seed

Safe to run again: users keep their id, and unchanged documents are not re-embedded.
"""

import json
from pathlib import Path

from rag import auth, store

DATA = Path(__file__).resolve().parent.parent / "data"
DEMO = DATA / "demo_users.json"
PUBLIC = ["handbook.md", "it_error_codes.md"]


def demo() -> dict:
    return json.loads(DEMO.read_text())


def seed() -> dict[str, auth.User]:
    """Create the demo users and ingest their documents. Returns username -> User."""
    store.init_db()
    config, users = demo(), {}
    for name in PUBLIC:  # no owner: visible to everyone
        print(f"{name}: {store.ingest((DATA / name).read_text(), name)} (everyone)")
    for entry in config["users"]:
        users[entry["username"]] = auth.create_user(entry["username"], entry["password"], entry["teams"])
    for doc in config["documents"]:
        owner = users[doc["owner"]]
        team_id = next((i for i, name in owner.teams.items() if name == doc.get("team")), None)
        status = store.ingest((DATA / doc["file"]).read_text(), doc["file"],
                              owner_id=owner.id, visibility=doc["visibility"], team_id=team_id)
        print(f"{doc['file']}: {status} ({doc['visibility']}, owner {owner.username})")
    return users


if __name__ == "__main__":
    seed()
    print("Users:", ", ".join(u["username"] for u in demo()["users"]), "- passwords are in data/demo_users.json")
