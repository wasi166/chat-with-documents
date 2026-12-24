"""Who is asking (Step 10): users, passwords and login sessions.

    login("sara", password) -> token         authentication: prove who you are, once
    user_for_token(token)   -> User | None   every later request shows the token instead

What a user may then *see* is decided in rag/store.py, inside the search query.
"""

import base64
import hashlib
import hmac
import os
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from rag import store

# scrypt is slow and memory-hungry on purpose: about 0.4 s and 128 MB per guess, so
# guessing billions of passwords from a stolen table is not affordable.
SCRYPT_N, SCRYPT_R, SCRYPT_P = 2**17, 8, 1
SESSION_HOURS = 8


@dataclass
class User:
    id: int
    username: str
    teams: dict[int, str] = field(default_factory=dict)  # team id -> name

    @property
    def team_ids(self) -> list[int]:
        return list(self.teams)


# --- Passwords ---------------------------------------------------------------------


def hash_password(password: str) -> str:
    """'scrypt$n$r$p$salt$hash'. The salt is random, so equal passwords get different
    hashes; the settings are stored too, so they can be raised later without a reset."""
    salt, n = os.urandom(16), SCRYPT_N
    digest = _scrypt(password, salt, n, SCRYPT_R, SCRYPT_P)
    return f"scrypt${n}${SCRYPT_R}${SCRYPT_P}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, n, r, p, salt, digest = stored.split("$")
        expected = base64.b64decode(digest)
        actual = _scrypt(password, base64.b64decode(salt), int(n), int(r), int(p))
    except ValueError:
        return False
    return hmac.compare_digest(actual, expected)  # takes the same time wherever they differ


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=n, r=r, p=p, maxmem=2**28, dklen=32)


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


# Checked when the username doesn't exist, so a wrong username takes as long as a wrong
# password and the response time doesn't reveal which names are real.
_DUMMY_HASH = hash_password("no such user")


# --- Users and teams ------------------------------------------------------------------


def create_user(username: str, password: str, teams: list[str] = ()) -> User:
    """Create the user (or reset the password of an existing one) and put them in `teams`."""
    with store.connect() as conn:
        user_id = conn.execute(
            """INSERT INTO users (username, password_hash) VALUES (%s, %s)
               ON CONFLICT (username) DO UPDATE SET password_hash = EXCLUDED.password_hash
               RETURNING id""",
            (username, hash_password(password)),
        ).fetchone()[0]
        for name in teams:
            conn.execute("INSERT INTO teams (name) VALUES (%s) ON CONFLICT DO NOTHING", (name,))
            conn.execute(
                """INSERT INTO memberships (user_id, team_id)
                   SELECT %s, id FROM teams WHERE name = %s ON CONFLICT DO NOTHING""",
                (user_id, name),
            )
        return _load_user(conn, user_id)


def _load_user(conn, user_id: int) -> User:
    username = conn.execute("SELECT username FROM users WHERE id = %s", (user_id,)).fetchone()[0]
    teams = conn.execute(
        "SELECT t.id, t.name FROM memberships m JOIN teams t ON t.id = m.team_id WHERE m.user_id = %s ORDER BY t.name",
        (user_id,),
    ).fetchall()
    return User(user_id, username, dict(teams))


# --- Sessions ------------------------------------------------------------------------------


def login(username: str, password: str) -> tuple[str, datetime] | None:
    """(token, expiry) if the password is right, else None. The token is shown once:
    only its hash is stored."""
    with store.connect() as conn:
        row = conn.execute("SELECT id, password_hash FROM users WHERE username = %s", (username,)).fetchone()
        if not verify_password(password, row[1] if row else _DUMMY_HASH) or not row:
            return None
        token = secrets.token_urlsafe(32)  # 256 random bits: can't be guessed
        expires = datetime.now(timezone.utc) + timedelta(hours=SESSION_HOURS)
        conn.execute("DELETE FROM sessions WHERE expires_at < now()")  # tidy up old ones
        conn.execute(
            "INSERT INTO sessions (token_hash, user_id, expires_at) VALUES (%s, %s, %s)",
            (_token_hash(token), row[0], expires),
        )
    return token, expires


def user_for_token(token: str) -> User | None:
    """The logged-in user, with their teams as they are right now (not as at login)."""
    with store.connect() as conn:
        row = conn.execute(
            "SELECT user_id FROM sessions WHERE token_hash = %s AND expires_at > now()", (_token_hash(token),)
        ).fetchone()
        return _load_user(conn, row[0]) if row else None


def logout(token: str) -> None:
    with store.connect() as conn:
        conn.execute("DELETE FROM sessions WHERE token_hash = %s", (_token_hash(token),))


def _token_hash(token: str) -> str:
    # A fast hash is enough here: the token is 256 random bits, not a guessable password.
    return hashlib.sha256(token.encode()).hexdigest()
