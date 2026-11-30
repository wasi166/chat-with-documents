"""Calling the LLM (Step 02). The only file that talks to a model.

Two backends, picked with LLM_BACKEND in .env:
- "api"          Anthropic SDK + ANTHROPIC_API_KEY (pay per token; what production uses)
- "claude-code"  the Claude Code CLI in headless mode (`claude -p`), billed to your
                 Claude subscription. For local learning only: it can't serve other users.
"""

import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache

import anthropic
from dotenv import load_dotenv

# Reads settings such as LLM_BACKEND and ANTHROPIC_API_KEY from a local .env file
# (git-ignored), if there is one.
load_dotenv()

BACKEND = os.environ.get("LLM_BACKEND", "api")

# The API takes exact model IDs. The CLI also takes aliases: "opus" means the newest
# Opus that your installed Claude Code version knows about.
DEFAULT_MODEL = "claude-opus-5-5" if BACKEND == "api" else "opus"

# How hard the model thinks before answering: low | medium | high | xhigh | max.
# Answering from a handful of passages is easy, so "low" keeps it fast and cheap.
# (API backend only; the CLI uses its own setting.)
DEFAULT_EFFORT = "low"


@dataclass
class LLMResponse:
    text: str
    model: str  # the model that actually answered
    input_tokens: int
    output_tokens: int
    stop_reason: str
    backend: str


def generate(
    system: str,
    user: str,
    model: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
    max_tokens: int = 16000,
) -> LLMResponse:
    """Send one system prompt + one user message, return the text reply."""
    if BACKEND == "claude-code":
        return _generate_claude_code(system, user, model)
    if BACKEND == "api":
        return _generate_api(system, user, model, effort, max_tokens)
    raise ValueError(f"Unknown LLM_BACKEND {BACKEND!r}: use 'api' or 'claude-code'.")


# --- Backend 1: Anthropic API -------------------------------------------------


@lru_cache(maxsize=1)
def get_client() -> anthropic.Anthropic:
    """One client per process. It finds ANTHROPIC_API_KEY in the environment."""
    return anthropic.Anthropic()


def _generate_api(system: str, user: str, model: str, effort: str, max_tokens: int) -> LLMResponse:
    response = get_client().beta.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": effort},
        # If a safety classifier declines the request, retry it on a fallback model
        # inside the same call instead of failing.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )

    if response.stop_reason == "refusal":
        text = "The model declined to answer this request."
    else:
        # The reply is a list of blocks (thinking, text, ...); keep only the text.
        text = "".join(block.text for block in response.content if block.type == "text")

    return LLMResponse(
        text=text,
        model=response.model,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        stop_reason=response.stop_reason,
        backend="api",
    )


# --- Backend 2: Claude Code CLI (your subscription) ---------------------------


def _generate_claude_code(system: str, user: str, model: str) -> LLMResponse:
    command = [
        "claude",
        "-p",  # headless: answer once and exit
        "--model", model,
        "--system-prompt", system,  # replaces Claude Code's own coding-agent prompt
        "--tools", "",  # no tools: it can only answer, not read files or run commands
        "--output-format", "json",  # answer + metadata as one JSON object
        "--no-session-persistence",  # don't save every question as a Claude Code session
    ]

    # Without this, an ANTHROPIC_API_KEY in .env would make the CLI bill the API
    # instead of the subscription.
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}

    try:
        completed = subprocess.run(
            command,
            input=user,  # the prompt goes in through stdin (no length limit)
            capture_output=True,
            text=True,
            timeout=180,
            env=env,
            cwd=tempfile.gettempdir(),  # a neutral folder, so no project files leak in
        )
    except FileNotFoundError as error:
        raise RuntimeError("The `claude` command was not found. Install Claude Code first.") from error

    try:
        data = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"Claude Code failed: {completed.stderr or completed.stdout}") from error

    if data.get("is_error"):
        raise RuntimeError(f"Claude Code returned an error: {data.get('result')}")

    usage = data.get("usage", {})
    # modelUsage is keyed by the full model name, e.g. "claude-opus-4-5-20251101".
    used_model = next(iter(data.get("modelUsage", {})), model)

    return LLMResponse(
        text=data["result"],
        model=used_model,
        input_tokens=usage.get("input_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
        stop_reason=data.get("subtype", "success"),
        backend="claude-code",
    )
