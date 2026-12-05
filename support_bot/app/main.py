"""FastAPI service exposing the chatbot.

Run:  uvicorn app.main:app --reload
Docs: http://localhost:8000/docs      UI: http://localhost:8000/
"""
from __future__ import annotations

import logging
import os
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .db import Database
from .dialogue import DialogueManager
from .nlp import IntentEngine

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
STATIC = Path(__file__).parent / "static"
SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=500)
    session_id: str | None = Field(None, description="Omit to start a new conversation")


class ChatResponse(BaseModel):
    session_id: str
    interaction_id: int
    reply: str
    intent: str
    confidence: float
    resolved_by: str
    suggestions: list[str]


class FeedbackRequest(BaseModel):
    interaction_id: int
    helpful: bool


def create_app(db_path: str | None = None, backend: str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db = Database(db_path)
        engine = IntentEngine(backend=backend)
        app.state.db = db
        app.state.engine = engine
        app.state.dialogue = DialogueManager(engine, db)
        yield

    app = FastAPI(title="Saw - Personal AI Assistant", version="2.0.0", lifespan=lifespan)

    def admin(x_admin_token: str | None = Header(None)):
        """Set ADMIN_TOKEN to protect /admin/*. If unset, admin routes are open (dev only)."""
        expected = os.getenv("ADMIN_TOKEN")
        if expected and x_admin_token != expected:
            raise HTTPException(401, "Invalid or missing X-Admin-Token")

    @app.get("/health")
    def health():
        return {"status": "ok", "backend": app.state.engine.backend.name,
                "intents": len(app.state.engine.intents)}

    @app.post("/chat", response_model=ChatResponse)
    def chat(req: ChatRequest):
        message = req.message.strip()
        if not message:
            raise HTTPException(422, "message must not be blank")
        sid = req.session_id or uuid.uuid4().hex
        if not SESSION_RE.match(sid):
            raise HTTPException(422, "session_id must be 8-64 chars of letters, digits, _ or -")
        reply = app.state.dialogue.respond(sid, message)
        iid = app.state.db.log_interaction(sid, message, reply.text, reply.intent,
                                           reply.confidence, reply.resolved_by, reply.latency_ms)
        return ChatResponse(session_id=sid, interaction_id=iid, reply=reply.text,
                            intent=reply.intent, confidence=round(reply.confidence, 3),
                            resolved_by=reply.resolved_by, suggestions=reply.suggestions)

    @app.post("/feedback")
    def feedback(req: FeedbackRequest):
        if not app.state.db.set_feedback(req.interaction_id, 1 if req.helpful else -1):
            raise HTTPException(404, "interaction not found")
        return {"ok": True}

    @app.get("/history/{session_id}")
    def history(session_id: str):
        return app.state.db.history(session_id)

    @app.get("/admin/logs", dependencies=[Depends(admin)])
    def logs(limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0),
             intent: str | None = None, resolved_by: str | None = None):
        return app.state.db.logs(limit, offset, intent, resolved_by)

    @app.get("/admin/stats", dependencies=[Depends(admin)])
    def stats():
        return app.state.db.stats()

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
