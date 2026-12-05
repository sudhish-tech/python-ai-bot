import re

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.nlp import IntentEngine, preprocess

# Paraphrases that do NOT appear in data/faq.json - measures generalisation.
HELD_OUT = [
    ("hello there my friend", "greeting"),
    ("catch you later", "goodbye"),
    ("many thanks", "thanks"),
    ("who are you exactly", "about_me"),
    ("what are your abilities", "capabilities"),
    ("what's the time right now", "time"),
    ("which day is it today", "date"),
    ("remind me to pay the electricity bill", "todo_add"),
    ("what tasks do i have pending", "todo_list"),
    ("mark task 2 as finished", "todo_done"),
    ("jot down that the gate code is 4411", "note_add"),
    ("read me my saved notes", "note_list"),
    ("make me laugh with something funny", "joke"),
    ("i need some motivation today", "motivation"),
    ("how's it going", "how_are_you"),
    ("are my messages stored anywhere", "privacy"),
    ("what is the weather like", "out_of_scope"),
    ("book a flight to delhi", "out_of_scope"),
]


@pytest.fixture(scope="module")
def engine():
    return IntentEngine(backend="tfidf")


@pytest.fixture()
def client(tmp_path):
    with TestClient(create_app(db_path=str(tmp_path / "t.db"), backend="tfidf")) as c:
        yield c


def chat(client, msg, sid=None):
    r = client.post("/chat", json={"message": msg, "session_id": sid})
    assert r.status_code == 200, r.text
    return r.json()


def test_preprocess():
    assert preprocess("Show my TO-DO list") == "show todo list"
    assert preprocess("I can't log in") == "cannot log"


def test_held_out_accuracy(engine):
    wrong = [(q, want, engine.predict(q).intent) for q, want in HELD_OUT
             if engine.predict(q).intent != want]
    acc = 1 - len(wrong) / len(HELD_OUT)
    assert acc >= 0.85, f"accuracy {acc:.0%}; wrong: {wrong}"


def test_every_suggestion_chip_resolves(engine):
    """Chips are sent back as user messages, so each must be understood."""
    for intent in engine.intents:
        for chip in intent.suggestions:
            assert engine.predict(chip).score >= engine.high, chip


def test_persona_and_logging(client):
    out = chat(client, "who are you")
    assert out["intent"] == "about_me" and "Saw" in out["reply"]
    logs = client.get("/admin/logs").json()
    assert len(logs) == 1 and logs[0]["user_message"] == "who are you" and logs[0]["latency_ms"] >= 0


def test_time_and_date(client):
    assert re.search(r"\d{1,2}:\d{2} (AM|PM) \(", chat(client, "what time is it")["reply"])
    assert re.search(r"Today is \w+, \d{2} \w+ \d{4}", chat(client, "what is today's date")["reply"])


def test_todo_inline_list_and_complete(client):
    a = chat(client, "add buy milk to my todo list")
    assert a["intent"] == "todo_add" and '"buy milk"' in a["reply"]
    chat(client, "remind me to call mom", a["session_id"])
    lst = chat(client, "show my to-do list", a["session_id"])["reply"]
    assert "1. buy milk" in lst and "2. call mom" in lst
    done = chat(client, "mark task 1 as done", a["session_id"])["reply"]
    assert "buy milk" in done and "1 left" in done
    assert "1. call mom" in chat(client, "what are my todos", a["session_id"])["reply"]
    assert "couldn't find task 9" in chat(client, "complete todo 9")["reply"]


def test_todo_slot_filling(client):
    a = chat(client, "add a todo")
    assert "what should I add" in a["reply"]
    b = chat(client, "buy groceries", a["session_id"])
    assert b["resolved_by"] == "slot" and '"buy groceries"' in b["reply"]
    # Asking for the number when it is missing
    c = chat(client, "mark a task as done", a["session_id"])
    assert "Which task number" in c["reply"]
    d = chat(client, "1", a["session_id"])
    assert d["resolved_by"] == "slot" and "buy groceries" in d["reply"]


def test_slot_dropped_when_user_changes_topic(client):
    a = chat(client, "take a note")
    assert "note down" in a["reply"]
    b = chat(client, "what time is it", a["session_id"])
    assert b["intent"] == "time"
    c = chat(client, "show my notes", a["session_id"])
    assert "haven't saved any notes" in c["reply"]


def test_notes(client):
    a = chat(client, "note that the gate code is 4411")
    assert 'Noted: "the gate code is 4411"' in a["reply"]
    assert "1. the gate code is 4411" in chat(client, "show my notes")["reply"]


def test_items_shared_across_sessions(client):
    chat(client, "add water the plants to my todo list")
    other = chat(client, "show my todo list")  # new session
    assert "water the plants" in other["reply"]


def test_followup_uses_context(client):
    a = chat(client, "tell me a joke")
    b = chat(client, "another one", a["session_id"])
    assert b["intent"] == "joke" and b["resolved_by"] in ("direct", "context")


def test_out_of_scope_and_fallback(client):
    a = chat(client, "what is the weather today")
    assert a["intent"] == "out_of_scope" and a["resolved_by"] == "fallback"
    b = chat(client, "purple monkey dishwasher", a["session_id"])
    assert b["resolved_by"] == "fallback" and b["intent"] == "unknown"
    c = chat(client, "asdf qwerty", a["session_id"])
    assert "What are your features" in c["reply"]
    d = chat(client, "what time is it", a["session_id"])  # good message resets the streak
    assert d["intent"] == "time"


def test_feedback_history_and_stats(client):
    a = chat(client, "hello")
    assert client.post("/feedback", json={"interaction_id": a["interaction_id"], "helpful": True}).json()["ok"]
    assert client.post("/feedback", json={"interaction_id": 9999, "helpful": True}).status_code == 404
    chat(client, "purple monkey dishwasher", a["session_id"])
    hist = client.get(f"/history/{a['session_id']}").json()
    assert [h["user_message"] for h in hist] == ["hello", "purple monkey dishwasher"]
    s = client.get("/admin/stats").json()
    assert s["interactions"] == 2 and s["feedback_positive"] == 1 and s["fallback_rate"] == 0.5
    assert s["unanswered"][0]["user_message"] == "purple monkey dishwasher"


def test_validation_and_admin_auth(client, monkeypatch):
    assert client.post("/chat", json={"message": ""}).status_code == 422
    assert client.post("/chat", json={"message": "   "}).status_code == 422
    assert client.post("/chat", json={"message": "hi", "session_id": "bad id!"}).status_code == 422
    monkeypatch.setenv("ADMIN_TOKEN", "s3cret")
    assert client.get("/admin/logs").status_code == 401
    assert client.get("/admin/logs", headers={"X-Admin-Token": "s3cret"}).status_code == 200


def test_sql_injection_is_inert(client):
    chat(client, "add '); DROP TABLE items; -- to my todo list")
    assert "DROP TABLE" in chat(client, "show my todo list")["reply"]
    assert client.get("/admin/stats").json()["open_todos"] == 1


def test_health_and_ui(client):
    assert client.get("/health").json()["status"] == "ok"
    assert "<h1>Saw</h1>" in client.get("/").text
