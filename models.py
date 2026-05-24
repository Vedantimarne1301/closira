"""
models.py
---------
Shared Pydantic models for the Bloom Aesthetics AI workflow.
Used by both workflow.py (internal state) and api.py (request/response).

Using Pydantic BaseModel instead of dataclasses gives us:
  - Runtime type validation on every field assignment
  - Easy .model_dump() / .model_json() for API serialisation
  - Clear schema documentation via FastAPI's auto-generated docs
"""

from enum import Enum
from typing import Dict, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class Stage(str, Enum):
    FAQ = "faq"
    QUALIFICATION = "qualification"
    ESCALATED = "escalated"
    SUMMARY = "summary"


class EscalationCategory(str, Enum):
    SENTIMENT = "sentiment"
    OUT_OF_SCOPE = "out_of_scope"
    MEDICAL = "medical"
    COMPLAINT = "complaint"
    EXPLICIT_REQUEST = "explicit_request"
    PRICING_NEGOTIATION = "pricing_negotiation"
    LOW_CONFIDENCE = "low_confidence"
    NONE = "none"


# ---------------------------------------------------------------------------
# Internal workflow state models
# ---------------------------------------------------------------------------

class EscalationEvent(BaseModel):
    triggered: bool
    reason: str = ""
    category: str = ""
    confidence: float = 0.0


class LeadProfile(BaseModel):
    service_interest: str = ""
    experience_level: str = ""    # "new" | "returning" | ""
    purchase_intent: str = ""     # "ready" | "researching" | ""
    answers: Dict[str, str] = Field(default_factory=dict)
    qualification_complete: bool = False


class SessionState(BaseModel):
    stage: Stage = Stage.FAQ
    lead: LeadProfile = Field(default_factory=LeadProfile)
    escalation: Optional[EscalationEvent] = None
    unanswered_count: int = 0      # consecutive out-of-scope questions
    qualification_step: int = 0    # 0, 1, 2 → maps to 3 qualification questions
    turn_count: int = 0


# ---------------------------------------------------------------------------
# API request / response models
# (also imported directly in api.py)
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    session_id: str = Field(..., description="Unique ID per customer conversation.")
    message: str = Field(..., min_length=1, description="Customer message text.")


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    stage: str
    escalated: bool
    escalation_reason: Optional[str] = None
    escalation_category: Optional[str] = None


class QualifyRequest(BaseModel):
    session_id: str = Field(..., description="Existing session ID to transition to qualification.")


class QualifyResponse(BaseModel):
    session_id: str
    reply: str
    stage: str


class SummaryRequest(BaseModel):
    session_id: str


class SummaryResponse(BaseModel):
    session_id: str
    summary: dict


class SessionStateResponse(BaseModel):
    session_id: str
    stage: str
    turn_count: int
    escalated: bool
    escalation_reason: Optional[str] = None
    qualification_complete: bool
    lead_profile: Dict[str, str]