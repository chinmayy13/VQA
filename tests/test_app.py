"""The website's server, with a stand-in for the model."""

import io
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app as website
from vqa import VQA
from vqa.engine import GRID


def picture() -> bytes:
    image = Image.new("RGB", (280, 280), "white")
    image.paste("#ff0000", (0, 0, 80, 80))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def wait_for(condition) -> None:
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


@pytest.fixture
def client(color_backend):
    color_backend.device = "cpu"
    client = TestClient(website.create_app(lambda: VQA(color_backend)))
    wait_for(lambda: client.get("/api/status").json()["ready"])
    return client


@pytest.fixture
def photo(client):
    return client.post("/api/photos", content=picture()).json()["photo"]


def events(reply) -> list[dict]:
    assert reply.status_code == 200, reply.text
    return [json.loads(line) for line in reply.text.splitlines()]


def test_ask_sends_the_answer_before_the_check(client, photo):
    body = {"photo": photo, "question": "which color is in the corner?"}
    answer, check = events(client.post("/api/ask", json=body))
    assert (answer["type"], answer["answer"]) == ("answer", "red")
    assert (check["type"], check["verdict"]) == ("check", "grounded")


def test_evidence_points_at_the_red_corner(client, photo):
    body = {"photo": photo, "question": "which color is in the corner?"}
    *steps, done = events(client.post("/api/evidence", json=body))
    assert sum(len(s["drops"]) for s in steps) == 49
    assert done["localized"]
    assert max(done["peak"]) < 0.3


def test_examine_sends_several_findings(client, photo):
    found = events(client.post("/api/examine", json={"photo": photo}))
    assert len(found) >= 4
    assert all(f["check"]["verdict"] and f["answer"]["answer"] for f in found)


def test_bad_uploads_and_unknown_photos(client, photo, monkeypatch):
    assert client.post("/api/photos", content=b"hello").status_code == 400
    monkeypatch.setattr(website, "MAX_BYTES", 10)
    assert client.post("/api/photos", content=picture()).status_code == 413
    body = {"photo": "nope", "question": "what?"}
    assert client.post("/api/ask", json=body).status_code == 404
    assert client.post("/api/ask", json={**body, "question": "x" * 201}).status_code == 422
    # Only punctuation gets past the length check, and is refused by the engine.
    (error,) = events(client.post("/api/ask", json={"photo": photo, "question": "??"}))
    assert error == {"type": "error", "message": "The question is empty."}


@pytest.mark.parametrize("url", ["http://127.0.0.1/x.png", "file:///etc/passwd", "app.py"])
def test_links_cannot_reach_files_or_the_local_network(client, url):
    assert client.post("/api/photos/from-url", json={"url": url}).status_code == 400


def test_old_photos_are_forgotten(client, photo, monkeypatch):
    assert client.get(f"/api/photos/{photo}").headers["content-type"] == "image/jpeg"
    monkeypatch.setattr(website, "PHOTO_LIFETIME", -1)
    assert client.get(f"/api/photos/{photo}").status_code == 404


def test_slots_are_given_back(client, photo):
    body = {"photo": photo, "question": "which color?"}
    for _ in range(website.MAX_JOBS * 2):
        events(client.post("/api/ask", json=body))
    slots = client.app.state.eyewitness.jobs
    for _ in range(website.MAX_JOBS):
        assert slots.acquire(blocking=False)
    assert client.post("/api/ask", json=body).status_code == 503


def test_page_opens_while_the_model_loads_and_reports_failure():
    gate = threading.Event()

    def loader():
        gate.wait(5)
        raise OSError("no such model")

    threading.excepthook, keep = lambda args: None, threading.excepthook
    try:
        client = TestClient(website.create_app(loader))
        assert "Eyewitness" in client.get("/").text
        assert client.get("/api/status").json()["ready"] is False
        gate.set()
        wait_for(lambda: client.get("/api/status").json()["error"])
    finally:
        threading.excepthook = keep


def test_pages_only_load_their_own_files(client):
    for path in ("/", "/how-it-works", "/js/main.js", "/samples/cat.png"):
        reply = client.get(path)
        assert reply.status_code == 200, path
        assert "default-src 'self'" in reply.headers["content-security-policy"]
    assert client.get("/../app.py").status_code == 404


def test_the_old_explanation_page_leads_to_its_section(client):
    reply = client.get("/how-it-works", follow_redirects=False)
    assert reply.headers["location"] == "/#verdicts"
    assert 'id="verdicts"' in client.get("/").text


def test_recorded_answers_are_complete(client):
    recorded = client.get("/recorded.json").json()
    for cover in recorded["covers"]:
        assert len(cover["drops"]) == len(cover["said"]) == GRID * GRID
        assert client.get(f"/samples/{cover['photo']}").status_code == 200
    shown = {item["verdict"] for item in recorded["verdicts"]}
    assert shown == {"grounded", "shaky", "guess"}
