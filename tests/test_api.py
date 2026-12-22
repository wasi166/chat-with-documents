"""API tests (Step 08). No LLM, no database and no models: all three are replaced by fakes.

Run (from the project root):  python -m pytest
"""

import json
import subprocess
import threading
import time
from types import SimpleNamespace

import psycopg
import pytest
from fastapi.testclient import TestClient

import api.main as main
from rag import answer, llm, store
from rag.chunking import Chunk, Source
from rag.llm import LLMError, LLMResponse, TextStream

SOURCES = [Source(Chunk("Notice is 4 weeks.", "handbook.md", "Leaving > Notice period", 0), 0.6, 5.0)]
PIECES = ["Four weeks ", "[", "1]", "."]  # the citation is split, as in real streams


def reply(text="".join(PIECES)):
    return LLMResponse(text, "fake-model", 10, 5, "end_turn", "fake")


class FakeLLM:
    """Stands in for rag.llm: counts calls, and can fail halfway."""

    def __init__(self):
        self.calls, self.closed, self.fail_after = 0, 0, None

    def generate(self, system, user):
        self.calls += 1
        if self.fail_after is not None:
            raise LLMError("secret internal detail")
        return reply()

    def stream(self, system, user):
        self.calls += 1

        def pieces():
            for i, piece in enumerate(PIECES):
                if i == self.fail_after:
                    raise LLMError("secret internal detail")
                yield piece
            yield reply()

        def stop():
            self.closed += 1

        return TextStream(pieces(), stop)


@pytest.fixture
def fake(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(answer, "generate", fake.generate)
    monkeypatch.setattr(answer, "stream", fake.stream)
    monkeypatch.setattr(store, "search", lambda *args, **kwargs: SOURCES)
    return fake


@pytest.fixture
def client():
    # Not used as a context manager, so the startup code (loading models) doesn't run.
    return TestClient(main.app, base_url="http://127.0.0.1")


def read_events(text):
    """SSE text -> [(event, data)]"""
    blocks = [dict(line.split(": ", 1) for line in block.split("\n")) for block in text.strip().split("\n\n")]
    return [(b["event"], json.loads(b["data"])) for b in blocks]


# --- Requests ---------------------------------------------------------------------------


@pytest.mark.parametrize("body", [
    {}, {"question": ""}, {"question": "   "}, {"question": "x" * 1001},
    {"question": "ok", "top_k": 0}, {"question": "ok", "top_k": 9999},
])
@pytest.mark.parametrize("path", ["/ask", "/ask/stream", "/search"])
def test_bad_requests_never_reach_the_llm(client, fake, path, body):
    assert client.post(path, json=body).status_code == 422
    assert fake.calls == 0


def test_other_host_names_are_refused(client):
    assert client.get("/documents", headers={"Host": "evil.example"}).status_code == 400


# --- /ask and /search ----------------------------------------------------------------------


def test_ask(client, fake):
    body = client.post("/ask", json={"question": "How long is my notice?"}).json()
    assert body["answer"] == "Four weeks [1]."
    assert body["citations"] == [1]
    assert body["sources"][0]["document"] == "handbook.md"
    assert body["model"] == "fake-model"


def test_search_uses_no_llm(client, fake):
    assert len(client.post("/search", json={"question": "notice"}).json()["sources"]) == 1
    assert fake.calls == 0


@pytest.mark.parametrize("path", ["/ask", "/ask/stream"])
def test_nothing_relevant_means_i_dont_know_without_the_llm(client, fake, monkeypatch, path):
    monkeypatch.setattr(store, "search", lambda *args, **kwargs: [])
    response = client.post(path, json={"question": "Who won the World Cup?"})
    body = response.json() if path == "/ask" else read_events(response.text)[-1][1]
    assert response.status_code == 200
    assert body["answer"] == answer.NO_CONTEXT_ANSWER
    assert body["model"] is None
    assert fake.calls == 0


# --- /ask/stream -----------------------------------------------------------------------------


def test_stream_order_and_content(client, fake):
    response = client.post("/ask/stream", json={"question": "How long is my notice?"})
    events = read_events(response.text)
    assert response.headers["content-type"].startswith("text/event-stream")
    assert [name for name, _ in events] == ["sources"] + ["token"] * 4 + ["done"]
    assert "".join(data["text"] for name, data in events if name == "token") == "Four weeks [1]."
    assert events[-1][1]["citations"] == [1]  # found in the whole text, although it was split
    assert fake.closed == 1


def test_line_breaks_survive_the_sse_format():
    (event, data), = read_events(main.sse("token", {"text": "a\n\nevent: fake\r\né"}))
    assert (event, data["text"]) == ("token", "a\n\nevent: fake\r\né")


def test_llm_failure_halfway_becomes_an_error_event(client, fake):
    fake.fail_after = 2
    response = client.post("/ask/stream", json={"question": "notice"})
    assert response.status_code == 200  # already sent when it failed
    assert [name for name, _ in read_events(response.text)] == ["sources", "token", "token", "error"]
    assert "secret" not in response.text
    assert fake.closed == 1


# --- Services that are down ---------------------------------------------------------------------


def test_llm_down_is_503(client, fake):
    fake.fail_after = 0
    response = client.post("/ask", json={"question": "notice"})
    assert response.status_code == 503
    assert "secret" not in response.text


@pytest.mark.parametrize("path", ["/ask", "/ask/stream", "/search"])
def test_database_down_is_503_even_for_the_stream(client, fake, monkeypatch, path):
    def broken(*args, **kwargs):
        raise psycopg.OperationalError("password=secret")

    monkeypatch.setattr(store, "search", broken)
    response = client.post(path, json={"question": "notice"})
    assert response.status_code == 503
    assert "secret" not in response.text
    assert fake.calls == 0


def test_health_reports_the_database(client, monkeypatch):
    def broken():
        raise psycopg.OperationalError("down")

    monkeypatch.setattr(store, "connect", broken)
    response = client.get("/health")
    assert (response.status_code, response.json()["database"]) == (503, False)


# --- rag/llm.py: the two streaming backends, with a fake process and a fake client ------------------


def fake_cli(monkeypatch, script):
    """Run a small shell script where the code expects the `claude` command."""
    started = []
    real = subprocess.Popen

    def popen(command, **kwargs):
        started.append(real(["sh", "-c", script], **kwargs))
        return started[0]

    monkeypatch.setattr(llm.subprocess, "Popen", popen)
    return started


def line(data):
    return f"echo '{json.dumps(data)}'; "


TEXT = {"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi"}}}
RESULT = {"type": "result", "result": "Hi", "subtype": "success", "modelUsage": {"m": {}}, "usage": {"output_tokens": 1}}


def test_cli_stream(monkeypatch):
    fake_cli(monkeypatch, "cat > /dev/null; echo warning; " + line(TEXT) + line(RESULT))
    stream = llm._stream_claude_code("system", "user", "opus")
    assert list(stream) == ["Hi"]
    assert (stream.response.text, stream.response.model) == ("Hi", "m")


def test_cli_dying_halfway_is_an_error(monkeypatch):
    fake_cli(monkeypatch, "cat > /dev/null; " + line(TEXT) + "echo boom >&2; exit 1")
    stream = llm._stream_claude_code("system", "user", "opus")
    with pytest.raises(LLMError, match="boom"):
        list(stream)


def test_closing_frees_a_reader_that_is_waiting(monkeypatch):
    started = fake_cli(monkeypatch, "exec sleep 30")
    stream = llm._stream_claude_code("system", "user", "opus")
    errors = []

    def read():
        try:
            list(stream)
        except LLMError as error:
            errors.append(error)

    reader = threading.Thread(target=read)
    reader.start()
    time.sleep(0.2)
    stream.close()
    reader.join(timeout=2)
    assert not reader.is_alive()
    assert started[0].poll() is not None
    assert errors


class FakeAPIStream:
    """The parts of the SDK's stream object that rag/llm.py uses."""

    text_stream = iter(["Hel", "lo"])
    closed = False

    def __init__(self, stop_reason="end_turn"):
        self.stop_reason = stop_reason

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.closed = True

    def get_final_message(self):
        return SimpleNamespace(
            content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text="Hello")],
            model="claude", stop_reason=self.stop_reason, usage=SimpleNamespace(input_tokens=3, output_tokens=2),
        )


@pytest.mark.parametrize("stop_reason, text", [("end_turn", "Hello"), ("refusal", "The model declined to answer this request.")])
def test_api_stream(monkeypatch, stop_reason, text):
    reply_, sent = FakeAPIStream(stop_reason), {}
    reply_.text_stream = iter(["Hel", "lo"])
    messages = SimpleNamespace(stream=lambda **kwargs: sent.update(kwargs) or reply_)
    monkeypatch.setattr(llm, "get_client", lambda: SimpleNamespace(beta=SimpleNamespace(messages=messages)))
    stream = llm._stream_api("system", "user", "model", "low", 100)
    assert list(stream) == ["Hel", "lo"]
    assert stream.response.text == text  # a refusal replaces what was streamed
    assert sent["system"] == "system" and reply_.closed
