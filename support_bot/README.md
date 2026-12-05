# Saw: a personal AI assistant

Saw is a small NLP chatbot for personal use. It keeps your **to-dos and notes**, tells you the **time and date**,
tells jokes, and remembers what you were just talking about. Everything is stored in one local SQLite file.

**Stack:** Python, NLTK, scikit-learn, Hugging Face Transformers (optional), FastAPI, SQLite.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://localhost:8000 (chat UI) or http://localhost:8000/docs (API).

```bash
pytest -q          # 16 tests
```

## What you can say

| Say | Saw does |
|---|---|
| "add buy milk to my to-do list" / "remind me to call mom" | saves a to-do |
| "add a to-do" | asks *what should I add?*, then saves your next message |
| "show my to-do list" | lists open tasks, numbered |
| "mark task 2 as done" / "done with task 2" | completes it (asks for the number if you leave it out) |
| "note that the gate code is 4411" / "take a note" | saves a note |
| "show my notes" | lists notes |
| "what time is it" / "what's the date" | answers in your timezone (`timezone` in `data/faq.json`, default Asia/Kolkata) |
| "tell me a joke", then "another one" | jokes, with follow-up awareness |
| "motivate me", "who are you", "what are your features", "is my data private" | canned replies |

## How it works

```
message ─► DialogueManager ─► rules / IntentEngine ─► action or reply ─► SQLite log
                │  ▲
                ▼  │
        session context (SQLite)
```

| Layer | File | What it does |
|---|---|---|
| NLP | `app/nlp.py` | Lowercase, expand contractions, tokenize, drop stopwords, **NLTK Porter stemming**; scores the message against the example phrases in `data/faq.json`. |
| Dialogue | `app/dialogue.py` | Slot filling, command rules, follow-ups, fallback, and the to-do/note/time actions. |
| Storage | `app/db.py` | Sessions, interaction logs, feedback, to-dos and notes. |
| API | `app/main.py` | FastAPI endpoints + chat UI (`app/static/index.html`). |
| Knowledge | `data/faq.json` | Intents, example phrasings, replies, suggestion chips. |

**Matching backends.** `tfidf` (default) is offline and instant. `transformers` uses sentence embeddings and handles
paraphrases better:

```bash
pip install transformers torch
CHATBOT_BACKEND=transformers uvicorn app.main:app      # optional: CHATBOT_MODEL=<hf model id>
```
If the model can't load, Saw logs a warning and falls back to `tfidf`. Confidence thresholds differ per backend
(`high` / `low` in `app/nlp.py`); re-tune if you change models.

**Context.** (1) *Slot filling*: Saw asks a question and treats your next message as the answer, unless you clearly
change topic. (2) *Command rules*: "add X to my list" and "note that X" are matched by regex first, because free text
would otherwise drown the command words. (3) *Follow-ups*: short or pronoun-style messages ("another one") are re-scored
with the previous topic. (4) *Fallback*: unclear messages get "did you mean…?" buttons.

## Your data
- To-dos and notes live in the `items` table and are shared across chats, so "New chat" doesn't lose them.
- Chat history, confidence scores and feedback are logged in `interactions`. Nothing leaves your machine.
- Delete `chatbot.db` to wipe everything. Set `CHATBOT_DB=/path/to/file.db` to store it elsewhere.

```bash
sqlite3 chatbot.db "SELECT id, text FROM items WHERE kind='todo' AND done=0"
```

## API

| Method & path | Purpose |
|---|---|
| `POST /chat` `{message, session_id?}` | Reply + `intent`, `confidence`, `resolved_by` (direct, rule, context, slot, fallback), `suggestions` |
| `POST /feedback` `{interaction_id, helpful}` | 👍/👎 on a reply |
| `GET /history/{session_id}` | Conversation so far |
| `GET /admin/logs`, `GET /admin/stats` | Interaction log; stats incl. open to-dos, notes, fallback rate, unanswered questions |
| `GET /health` | Liveness + active backend |

Set `ADMIN_TOKEN=...` to require an `X-Admin-Token` header on `/admin/*` (open if unset, fine for local use only).

## Teaching Saw new things
Add an intent to `data/faq.json` with 6-10 varied `examples`, a `response` (or `variants`), a short `topic`, and
optional `suggestions`/`label`. Restart. For behaviour that needs code (like to-dos), set `"action"` and handle it in
`DialogueManager._run_action`. Suggestion chips are sent back as messages, so each chip's wording must appear in an
intent's examples (a test enforces this). `/admin/stats` → `unanswered` shows what Saw didn't understand.

## Deploy / run in the background
```bash
docker build -t saw .
docker run -p 8000:8000 -v $PWD/data_store:/data saw
```

## Known limitations
- Matching is lexical by default; unusual phrasings can miss (17/18 on a held-out set, the miss being "read me my
  saved notes" → note_add). The transformers backend and extra examples help.
- It is not a general-knowledge model: questions outside its intents get a polite "can't do that yet".
- Single user: to-dos and notes are not separated per person.
