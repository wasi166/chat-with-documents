"""Calling the LLM (Step 02), in one piece or streamed (Step 08). The only file that talks to a model.

Two backends, picked with LLM_BACKEND in .env:
- "api"          Anthropic SDK + ANTHROPIC_API_KEY (pay per token; what production uses)
- "claude-code"  the Claude Code CLI in headless mode (`claude -p`), billed to your
                 Claude subscription. For local learning only: it can't serve other users.
"""

import json
import os
import subprocess
import tempfile
import threading
from collections.abc import Callable, Iterator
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

# A smaller, faster model for small jobs such as rewriting a question (Step 09).
FAST_MODEL = "claude-haiku-5-5" if BACKEND == "api" else "haiku"

# How hard the model thinks before answering: low | medium | high | xhigh | max.
# Answering from a handful of passages is easy, so "low" keeps it fast and cheap.
# (API backend only; the CLI uses its own setting.)
DEFAULT_EFFORT = "low"

TIMEOUT = 180  # seconds for one whole answer


class LLMError(RuntimeError):
    """The model could not be reached, or failed while answering."""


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


class TextStream:
    """A reply that arrives in pieces: `for text in stream`, then read `stream.response`.

    close() stops the model. It may be called from another thread while the loop is
    waiting for the next piece, which is how the API reacts when a user leaves."""

    def __init__(self, pieces: Iterator[str | LLMResponse], stop: Callable[[], None]):
        self._pieces, self._stop = pieces, stop
        self.response: LLMResponse | None = None  # set when the reply is complete

    def __iter__(self) -> Iterator[str]:
        for piece in self._pieces:
            if isinstance(piece, LLMResponse):
                self.response = piece  # always the last item
            else:
                yield piece

    def close(self) -> None:
        self._stop()


def stream(
    system: str,
    user: str,
    model: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
    max_tokens: int = 16000,
) -> TextStream:
    """Like generate(), but the text arrives while it is being written."""
    if BACKEND == "claude-code":
        return _stream_claude_code(system, user, model)
    if BACKEND == "api":
        return _stream_api(system, user, model, effort, max_tokens)
    raise ValueError(f"Unknown LLM_BACKEND {BACKEND!r}: use 'api' or 'claude-code'.")


# --- Backend 1: Anthropic API -------------------------------------------------


@lru_cache(maxsize=1)
def get_client() -> anthropic.Anthropic:
    """One client per process. It finds ANTHROPIC_API_KEY in the environment."""
    return anthropic.Anthropic()


def _api_request(system: str, user: str, model: str, effort: str, max_tokens: int) -> dict:
    return {
        "model": model,
        "max_tokens": max_tokens,
        "system": system,
        "messages": [{"role": "user", "content": user}],
        "output_config": {"effort": effort},
        # If a safety classifier declines the request, retry it on a fallback model
        # inside the same call instead of failing.
        "betas": ["server-side-fallback-2026-07-01"],
        "fallbacks": "default",
    }


def _generate_api(system: str, user: str, model: str, effort: str, max_tokens: int) -> LLMResponse:
    try:
        response = get_client().beta.messages.create(**_api_request(system, user, model, effort, max_tokens))
    except anthropic.AnthropicError as error:
        raise LLMError(f"Anthropic API failed: {error}") from error
    return _read_api_message(response)


def _stream_api(system: str, user: str, model: str, effort: str, max_tokens: int) -> TextStream:
    opened = []  # the open connection, so that stop() can reach it

    def pieces() -> Iterator[str | LLMResponse]:
        try:
            with get_client().beta.messages.stream(**_api_request(system, user, model, effort, max_tokens)) as reply:
                opened.append(reply)
                yield from reply.text_stream
                yield _read_api_message(reply.get_final_message())
        except anthropic.AnthropicError as error:
            raise LLMError(f"Anthropic API failed: {error}") from error

    return TextStream(pieces(), stop=lambda: [reply.close() for reply in opened])


def _read_api_message(response) -> LLMResponse:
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


def _claude_command(system: str, model: str, output: list[str]) -> list[str]:
    return [
        "claude",
        "-p",  # headless: answer once and exit
        "--model", model,
        "--system-prompt", system,  # replaces Claude Code's own coding-agent prompt
        "--tools", "",  # no tools: it can only answer, not read files or run commands
        "--output-format", *output,
        "--no-session-persistence",  # don't save every question as a Claude Code session
    ]


def _claude_env() -> dict[str, str]:
    """Without this, an ANTHROPIC_API_KEY in .env would make the CLI bill the API
    instead of the subscription."""
    return {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}


def _generate_claude_code(system: str, user: str, model: str) -> LLMResponse:
    try:
        completed = subprocess.run(
            _claude_command(system, model, ["json"]),  # answer + metadata as one JSON object
            input=user,  # the prompt goes in through stdin (no length limit)
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
            env=_claude_env(),
            cwd=tempfile.gettempdir(),  # a neutral folder, so no project files leak in
        )
    except FileNotFoundError as error:
        raise LLMError("The `claude` command was not found. Install Claude Code first.") from error
    except subprocess.TimeoutExpired as error:
        raise LLMError(f"Claude Code took longer than {TIMEOUT} seconds.") from error

    try:
        data = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise LLMError(f"Claude Code failed: {completed.stderr or completed.stdout}") from error
    return _read_claude_result(data, model)


def _read_claude_result(data: dict, model: str) -> LLMResponse:
    if data.get("is_error"):
        raise LLMError(f"Claude Code returned an error: {data.get('result')}")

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


def _stream_claude_code(system: str, user: str, model: str) -> TextStream:
    errors = tempfile.TemporaryFile("w+")  # a file can't fill up and block the CLI, a pipe can
    # One JSON object per line, including the partial text as it is written.
    command = _claude_command(system, model, ["stream-json", "--include-partial-messages", "--verbose"])
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
            env=_claude_env(),
            cwd=tempfile.gettempdir(),
        )
    except FileNotFoundError as error:
        errors.close()
        raise LLMError("The `claude` command was not found. Install Claude Code first.") from error

    def stop() -> None:
        if process.poll() is None:
            process.kill()  # the reader below then sees the end of the output

    def pieces() -> Iterator[str | LLMResponse]:
        timer = threading.Timer(TIMEOUT, stop)
        timer.start()
        try:
            try:
                process.stdin.write(user)
                process.stdin.close()
            except BrokenPipeError:
                pass  # it died at once; reported below
            for line in process.stdout:
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a warning, not an event
                if data.get("type") == "stream_event":
                    delta = data["event"].get("delta", {})
                    if delta.get("type") == "text_delta":
                        yield delta["text"]
                elif data.get("type") == "result":
                    yield _read_claude_result(data, model)
                    return  # no need to wait for the process to shut down
            errors.seek(0)
            raise LLMError(f"Claude Code stopped before finishing. {errors.read()[-500:]}".strip())
        finally:
            timer.cancel()
            stop()
            process.wait()
            process.stdout.close()
            errors.close()

    return TextStream(pieces(), stop)
