"""Dialogue manager: turns a user message + session context into a reply.

Context handling (all state lives in SQLite, so it survives restarts):
  1. slot filling - "add a to-do" -> asks what to add, then the next message is the item
                    (pending_slot / pending_intent).
  2. rules        - a few precise regexes for commands that carry free text ("add X to my list").
  3. follow-ups   - short/ambiguous messages ("another one", "show them") are re-scored
                    with the previous intent's topic prepended.
  4. fallback     - low confidence -> "did you mean ...?" buttons; repeated failures -> hint.
"""
from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass, field
from datetime import datetime

from .db import Database
from .nlp import Intent, IntentEngine, Prediction, preprocess

ANAPHORA = {"it", "that", "this", "they", "them", "those", "these", "another", "again"}
MAX_FOLLOWUP_TOKENS = 2  # content words after stopword removal

# Strip the command part of a message to leave the payload ("add buy milk to my todo list" -> "buy milk").
TODO_LEAD = re.compile(
    r"^\s*(?:please\s+)?(?:(?:add|put|create|make)\s+(?:a\s+|an\s+|new\s+)*(?:todo|to-do|task|reminder)?\s*[:\-]?\s*"
    r"|remind\s+me\s+to\s+|todo\s*[:\-]?\s*|new\s+(?:todo|task)\s*[:\-]?\s*|task\s*[:\-]?\s*)", re.I)
TODO_TAIL = re.compile(r"\s*\b(?:to|on|in|into)\s+(?:my|the)\s+(?:todo|to-do|to do|task|tasks)?\s*(?:list)?\s*$", re.I)
NOTE_LEAD = re.compile(
    r"^\s*(?:please\s+)?(?:(?:take|save|make|add|write|create|jot)\s+(?:a\s+|this\s+|down\s+)*(?:new\s+)?(?:note|down)?\s*(?:that|:|-)?\s*"
    r"|note\s+(?:that\s+)?|remember\s+(?:that\s+)?|write\s+this\s+down\s*:?\s*|jot\s+down\s+(?:that\s+)?)", re.I)
COMMAND_RULES = [
    (re.compile(r"^\s*(?:please\s+)?(?:add|put|create|make)\s+.+\b(?:to-?do|todo|tasks?|list)s?\b|"
                r"^\s*(?:please\s+)?remind\s+me\s+to\s+\S|^\s*todo\s*:", re.I), "todo_add"),
    (re.compile(r"^\s*(?:please\s+)?(?:note\s+that|remember\s+that|jot\s+down|write\s+down\s+that)\s+\S", re.I),
     "note_add"),
]
NUMBER_RE = re.compile(r"\b(\d{1,3})\b")
GENERIC_PAYLOAD = {"a todo", "a task", "todo", "task", "a note", "note", "a new task", "a new note", "this", "it"}


@dataclass
class Reply:
    text: str
    intent: str
    confidence: float
    resolved_by: str
    suggestions: list[str] = field(default_factory=list)
    latency_ms: float = 0.0


def extract_payload(message: str, lead: re.Pattern, tail: re.Pattern | None = None) -> str:
    text = lead.sub("", message, count=1)
    if tail is not None:
        text = tail.sub("", text)
    text = text.strip(" \t.:-")
    return "" if text.lower() in GENERIC_PAYLOAD else text


class DialogueManager:
    def __init__(self, engine: IntentEngine, db: Database):
        self.engine, self.db = engine, db
        self.name = engine.meta.get("name", "Assistant")
        try:
            from zoneinfo import ZoneInfo
            self.tz = ZoneInfo(engine.meta.get("timezone", "UTC"))
        except Exception:  # tzdata missing
            self.tz = None

    # ------------------------------------------------------------------
    def respond(self, session_id: str, message: str) -> Reply:
        t0 = time.perf_counter()
        state = self.db.get_session(session_id)
        reply = self._fill_slot(state, message) or self._classify(state, message)
        reply.latency_ms = (time.perf_counter() - t0) * 1000
        return reply

    # ------------------------------------------------------------------
    # Slot filling: we asked a question last turn and the next message answers it.
    def _fill_slot(self, state: dict, message: str) -> Reply | None:
        slot, sid = state["pending_slot"], state["id"]
        if not slot:
            return None
        pred = self.engine.predict(message)
        # A clear, different request means the user moved on: drop the question.
        if pred.score >= self.engine.high and pred.intent not in (state["pending_intent"], "out_of_scope", "unknown"):
            self.db.update_session(sid, pending_slot=None, pending_intent=None)
            return None
        if slot in ("todo_text", "note_text"):
            kind = "todo" if slot == "todo_text" else "note"
            self.db.update_session(sid, pending_slot=None, pending_intent=None, last_intent=state["pending_intent"],
                                   fallback_streak=0)
            return self._save_item(kind, message.strip(), "slot")
        if slot == "todo_number":
            m = NUMBER_RE.search(message)
            if not m:
                return Reply("Which task number? Say something like \"2\".", state["pending_intent"],
                             pred.score, "slot", ["Show my to-do list"])
            self.db.update_session(sid, pending_slot=None, pending_intent=None, last_intent="todo_done",
                                   fallback_streak=0)
            return self._complete(int(m.group(1)), "slot")
        return None

    # ------------------------------------------------------------------
    def _classify(self, state: dict, message: str) -> Reply:
        sid, eng = state["id"], self.engine
        pred = eng.predict(message)
        resolved_by = "direct"

        # Explicit commands ("add X to my todo list") carry free text that would drown out the
        # command words in similarity matching, so a few precise rules take priority.
        for pattern, name in COMMAND_RULES:
            if pattern.search(message):
                pred, resolved_by = Prediction(name, 1.0, [(name, 1.0)]), "rule"
                break

        # Follow-up resolution using the previous topic. Only for messages that look
        # like follow-ups AND are weak or ambiguous on their own (top-2 intents close).
        last = eng.by_name.get(state["last_intent"] or "")
        if (resolved_by != "rule" and last and last.topic
                and self._looks_like_followup(message) and self._ambiguous(pred)):
            combined = eng.predict(f"{last.topic} {message}")
            if combined.score >= eng.low and combined.score >= pred.score - 0.05:
                pred, resolved_by = combined, "context"

        if pred.intent == "unknown" or pred.score < eng.low:
            return self._fallback(state, pred)

        intent = eng.by_name[pred.intent]
        if intent.name == "out_of_scope":  # recognised, but not something we handle
            return Reply(intent.response, intent.name, pred.score, "fallback", intent.suggestions)
        self.db.update_session(sid, last_intent=intent.name, fallback_streak=0)

        if intent.action:
            return self._run_action(intent, message, state, pred.score, resolved_by)
        text = random.choice([intent.response, *intent.variants])
        return Reply(text, intent.name, pred.score, resolved_by, intent.suggestions)

    def _looks_like_followup(self, message: str) -> bool:
        """Pronoun reference ("it", "another"...) or a fragment of <= 2 content words."""
        words = set(re.findall(r"[a-z']+", message.lower()))
        return bool(ANAPHORA & words) or len(preprocess(message).split()) <= MAX_FOLLOWUP_TOKENS

    def _ambiguous(self, pred) -> bool:
        runner_up = pred.ranked[1][1] if len(pred.ranked) > 1 else 0.0
        return pred.score < self.engine.high or (pred.score - runner_up) < 0.10

    # ------------------------------------------------------------------
    # Actions that read or change data instead of returning canned text.
    def _run_action(self, intent: Intent, message: str, state: dict, score: float, by: str) -> Reply:
        sid, act = state["id"], intent.action
        mk = lambda text: Reply(text, intent.name, score, by, intent.suggestions)

        if act == "time":
            now = datetime.now(self.tz)
            return mk(f"It's {now:%I:%M %p} ({now.tzname()}).".replace("It's 0", "It's "))
        if act == "date":
            return mk(f"Today is {datetime.now(self.tz):%A, %d %B %Y}.")

        if act in ("todo_add", "note_add"):
            kind = act.split("_")[0]
            payload = extract_payload(message, TODO_LEAD if kind == "todo" else NOTE_LEAD,
                                      TODO_TAIL if kind == "todo" else None)
            if payload:
                return self._save_item(kind, payload, by)
            self.db.update_session(sid, pending_slot=f"{kind}_text", pending_intent=intent.name)
            what = "add to your to-do list" if kind == "todo" else "note down"
            return mk(f"Sure, what should I {what}?")

        if act == "todo_list":
            items = self.db.list_items("todo")
            if not items:
                return mk("Your to-do list is empty. Nice!")
            return mk("Your to-do list:\n" + "\n".join(f"{i}. {t['text']}" for i, t in enumerate(items, 1)))

        if act == "note_list":
            items = self.db.list_items("note")
            if not items:
                return mk("You haven't saved any notes yet.")
            return mk("Your notes:\n" + "\n".join(f"{i}. {t['text']}" for i, t in enumerate(items, 1)))

        if act == "todo_done":
            m = NUMBER_RE.search(message)
            if m:
                return self._complete(int(m.group(1)), by)
            if not self.db.list_items("todo"):
                return mk("There's nothing on your to-do list to complete.")
            self.db.update_session(sid, pending_slot="todo_number", pending_intent=intent.name)
            return mk("Which task number should I mark as done? Say \"show my to-do list\" to see them.")

        raise ValueError(f"unknown action {act!r}")

    def _save_item(self, kind: str, text: str, by: str) -> Reply:
        self.db.add_item(kind, text)
        if kind == "todo":
            n = len(self.db.list_items("todo"))
            return Reply(f"Added to your to-do list: \"{text}\" (you have {n} open).", "todo_add", 1.0, by,
                         ["Show my to-do list", "Add a to-do"])
        return Reply(f"Noted: \"{text}\"", "note_add", 1.0, by, ["Show my notes", "Take a note"])

    def _complete(self, position: int, by: str) -> Reply:
        text = self.db.complete_todo(position)
        if text is None:
            return Reply(f"I couldn't find task {position}. Say \"show my to-do list\" to see the numbers.",
                         "todo_done", 1.0, by, ["Show my to-do list"])
        left = len(self.db.list_items("todo"))
        return Reply(f"Done: \"{text}\". {left} left on your list.", "todo_done", 1.0, by, ["Show my to-do list"])

    # ------------------------------------------------------------------
    def _fallback(self, state: dict, pred) -> Reply:
        streak = state["fallback_streak"] + 1
        self.db.update_session(state["id"], fallback_streak=streak)
        if streak >= 2:
            return Reply("Sorry, I'm still not getting it. Try \"What are your features\" to see what I can do.",
                         "unknown", pred.score, "fallback", ["What are your features"])
        candidates = []
        for name, score in pred.ranked[:4]:
            label = self.engine.by_name[name].label
            if label and score > 0.05:
                candidates.append(label)
        text = "I'm not sure I understood that. Did you mean one of these?" if candidates \
            else "I'm not sure I understood that. Could you rephrase it?"
        return Reply(text, "unknown", pred.score, "fallback", candidates[:3])
