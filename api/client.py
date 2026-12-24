"""Log in to the API as one of the demo users (for the step pages and step scripts)."""

import json
from pathlib import Path

import httpx2

DEMO = Path(__file__).resolve().parent.parent / "data" / "demo_users.json"


def demo_users() -> list[dict]:
    """The demo accounts from data/demo_users.json ([] if the file is missing)."""
    return json.loads(DEMO.read_text())["users"] if DEMO.exists() else []


def login(api_url: str, username: str = "sara", password: str | None = None) -> dict[str, str]:
    """The header to send with every request: {"Authorization": "Bearer <token>"}.
    Without a password, the demo account's one is used."""
    if password is None:
        password = next((u["password"] for u in demo_users() if u["username"] == username), "")
    response = httpx2.post(f"{api_url}/login", json={"username": username, "password": password or "-"}, timeout=30)
    if response.status_code != 200:
        raise RuntimeError(f"Could not log in as {username}. Create the demo users first: python -m rag.seed")
    return {"Authorization": f"Bearer {response.json()['token']}"}
