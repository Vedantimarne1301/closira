"""
api.py
------
FastAPI REST API wrapper around the Bloom AI workflow.

Endpoints
---------
GET  /                       Health check
POST /chat                   Send a message, get an AI reply
POST /qualify                Transition session to lead qualification
POST /summary                Generate structured end-of-session summary
GET  /session/{session_id}   Inspect current session state
DELETE /session/{session_id} Clear a session from memory

Sessions are stored in-memory (dict keyed by session_id).
For production, replace with a Redis or database-backed session store.

Run:
    uvicorn api:app --reload --port 8000

Docs (Swagger UI):
    http://localhost:8000/docs
"""

import uuid
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

from models import (
    ChatRequest,
    ChatResponse,
    QualifyRequest,
    QualifyResponse,
    SessionStateResponse,
    SummaryRequest,
    SummaryResponse,
    Stage,
)
from workflow import BloomWorkflow

load_dotenv()

app = FastAPI(
    title="Bloom Aesthetics — AI Support API",
    description=(
        "Closira AI Engineering workflow: FAQ answering, lead qualification, "
        "escalation detection, and session summary. Powered by Groq + LangChain."
    ),
    version="1.0.0",
)

# In-memory session store: session_id (str) → BloomWorkflow instance
_sessions: dict[str, BloomWorkflow] = {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_or_create_session(session_id: str) -> BloomWorkflow:
    """Return existing session or instantiate a new BloomWorkflow."""
    if session_id not in _sessions:
        _sessions[session_id] = BloomWorkflow()
    return _sessions[session_id]


def _build_chat_response(session_id: str, reply: str, wf: BloomWorkflow) -> ChatResponse:
    esc = wf.state.escalation
    return ChatResponse(
        session_id=session_id,
        reply=reply,
        stage=wf.state.stage,
        escalated=esc is not None and esc.triggered,
        escalation_reason=esc.reason if esc else None,
        escalation_category=esc.category if esc else None,
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", tags=["Health"])
def health_check():
    """Simple liveness check."""
    return {"status": "ok", "service": "Bloom Aesthetics AI Support"}


@app.post("/chat", response_model=ChatResponse, tags=["Conversation"])
def chat(req: ChatRequest):
    """
    Send a customer message and receive an AI reply.

    - Creates a new session automatically if `session_id` is new.
    - Runs escalation check before every response.
    - Routes through FAQ, Qualification, or Escalated stage automatically.
    """
    wf = _get_or_create_session(req.session_id)
    reply = wf.handle_message(req.message)
    return _build_chat_response(req.session_id, reply, wf)


@app.post("/qualify", response_model=QualifyResponse, tags=["Conversation"])
def start_qualification(req: QualifyRequest):
    """
    Transition an existing session into lead qualification mode
    and return the first qualification question.
    """
    wf = _get_or_create_session(req.session_id)

    if wf.state.stage == Stage.ESCALATED:
        raise HTTPException(
            status_code=400,
            detail="Session is already escalated. Cannot start qualification."
        )

    reply = wf.start_qualification()
    return QualifyResponse(
        session_id=req.session_id,
        reply=reply,
        stage=wf.state.stage,
    )


@app.post("/summary", response_model=SummaryResponse, tags=["Conversation"])
def get_summary(req: SummaryRequest):
    """
    Generate a structured JSON session summary.

    Returns: customer intent, lead details, SOP gaps, escalation info,
    recommended next action, and overall session sentiment.
    """
    if req.session_id not in _sessions:
        raise HTTPException(status_code=404, detail="Session not found.")

    wf = _sessions[req.session_id]
    summary = wf.generate_summary()
    return SummaryResponse(session_id=req.session_id, summary=summary)


@app.get("/session/{session_id}", response_model=SessionStateResponse, tags=["Session"])
def get_session_state(session_id: str):
    """
    Inspect current session: stage, turn count, escalation status,
    and collected lead profile.
    """
    if session_id not in _sessions:
        raise HTTPException(status_code=404, detail="Session not found.")

    wf = _sessions[session_id]
    esc = wf.state.escalation
    lead = wf.state.lead

    return SessionStateResponse(
        session_id=session_id,
        stage=wf.state.stage,
        turn_count=wf.state.turn_count,
        escalated=esc is not None and esc.triggered,
        escalation_reason=esc.reason if esc else None,
        qualification_complete=lead.qualification_complete,
        lead_profile={
            "service_interest": lead.service_interest,
            "experience_level": lead.experience_level,
            "purchase_intent": lead.purchase_intent,
        },
    )


@app.delete("/session/{session_id}", tags=["Session"])
def delete_session(session_id: str):
    """Clear a session from memory once the conversation ends."""
    if session_id not in _sessions:
        raise HTTPException(status_code=404, detail="Session not found.")
    del _sessions[session_id]
    return {"status": "deleted", "session_id": session_id}