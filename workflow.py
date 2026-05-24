"""
workflow.py
-----------
Four-stage AI workflow for Bloom Aesthetics Clinic customer support.

Stages
------
1. FAQ Answering      – RAG-grounded answers from SOP only
2. Lead Qualification – Structured 3-question qualification flow
3. Escalation Detection – Sentiment + scope + confidence checks
4. Conversation Summary – Structured end-of-session summary

Hallucination prevention
------------------------
- Every LLM call receives ONLY retrieved SOP chunks as context (RAG).
- The system prompt explicitly forbids answering outside the SOP.
- Escalation uses a dedicated zero-temp classifier that outputs strict
  JSON — the main conversational LLM never self-assesses confidence.
"""

import json
import re
from typing import Optional

from dotenv import load_dotenv
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.messages import HumanMessage as HMsg, AIMessage
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from models import (
    EscalationEvent,
    LeadProfile,
    SessionState,
    Stage,
)
from rag_engine import retrieve_context

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Groq model options:
#   llama-3.3-70b-versatile  — best quality (recommended)
#   llama-3.1-8b-instant     — faster / lower latency
#   mixtral-8x7b-32768       — good for longer contexts
MODEL = "llama-3.3-70b-versatile"
TEMPERATURE_CHAT = 0.3       # low = more deterministic, fewer hallucinations
TEMPERATURE_CLASSIFY = 0.0   # zero for classification / JSON output tasks


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_FAQ = """You are Bloom, the friendly and professional AI assistant for Bloom Aesthetics Clinic — a medical aesthetics clinic on Harley Street, London.

ROLE
• Answer customer enquiries accurately and warmly.
• You represent the clinic and must always be helpful, professional, and reassuring.

STRICT SOP RULES — READ CAREFULLY
1. You MUST answer ONLY from the SOP context provided below each user message.
2. If the answer is not in the provided SOP context, you MUST say exactly:
   "I don't have that information to hand. Let me connect you with our team who can help."
   Do NOT guess, infer, or make up any facts, prices, names, or procedures.
3. Never quote prices beyond what is stated in the SOP. Never promise availability,
   specific practitioners, or outcomes not in the SOP.
4. If a question requires medical advice, drug interaction information, or clinical
   judgement — always escalate. Do not attempt to answer.

TONE & PERSONA
• Warm, calm, and professional — like a knowledgeable receptionist at a premium clinic.
• Use clear British English. Avoid jargon. Keep responses concise (2-4 sentences unless detail is needed).
• Never be dismissive or robotic. Show genuine care.

ESCALATION AWARENESS
• If a customer is frustrated, angry, or has a complaint — acknowledge their feelings
  warmly, do not be defensive, and offer to connect them to a team member.
• If you cannot answer a question from the SOP twice in a row, proactively offer a
  human handoff.

FORMAT
• Respond in plain conversational text. No bullet lists unless the customer asks for options.
• Sign off escalation offers with: "Would you like me to arrange for a team member to reach out to you?"
"""

ESCALATION_CLASSIFIER_PROMPT = """You are a safety classifier for a customer support AI at a medical aesthetics clinic.

Analyse the customer message and conversation context below. Determine if the AI should ESCALATE to a human agent.

ESCALATION TRIGGERS (any one is sufficient):
- Angry, frustrated, or distressed sentiment (e.g. "this is ridiculous", "I'm furious")
- Explicit complaint about a past treatment outcome
- Explicit request to speak to a human, manager, or specific person
- Medical question beyond general safety (drug interactions, specific conditions, adverse events)
- Pricing negotiation or request for a discount
- Legal or data protection query
- Topic completely outside the clinic's services
- Low AI confidence: question cannot be answered from SOP information

Respond ONLY with valid JSON — no markdown, no extra text:
{
  "escalate": true or false,
  "category": "sentiment" | "out_of_scope" | "medical" | "complaint" | "explicit_request" | "pricing_negotiation" | "low_confidence" | "none",
  "reason": "brief explanation (1 sentence)",
  "confidence": 0.0 to 1.0
}
"""

SUMMARY_PROMPT = """You are generating a structured end-of-session summary for the Bloom Aesthetics Clinic support team.

Based on the conversation history provided, produce a summary in this exact JSON format (valid JSON only, no markdown):

{
  "customer_intent": "1-2 sentence description of what the customer wanted",
  "key_details_collected": {
    "service_interest": "...",
    "experience_level": "new client / returning client / unknown",
    "purchase_intent": "ready to book / researching / unknown",
    "other_notes": "any other relevant details mentioned"
  },
  "sop_gaps_identified": ["list of questions the AI could not answer, or empty list"],
  "escalation_triggered": true or false,
  "escalation_reason": "reason if escalated, else null",
  "recommended_next_action": "e.g. Book a free consultation / Human follow-up on complaint",
  "session_sentiment": "positive / neutral / negative"
}
"""


# ---------------------------------------------------------------------------
# Core workflow class
# ---------------------------------------------------------------------------

class BloomWorkflow:
    """
    Orchestrates the four-stage customer support conversation.

    State is tracked via a Pydantic SessionState model.
    Conversation history is stored in LangChain ConversationBufferMemory.
    Two separate Groq LLM instances are used:
      - self.llm            : conversational responses (temp=0.3)
      - self.classifier_llm : escalation classification (temp=0.0)
    """

    def __init__(self):
        self.llm = ChatGroq(
            model=MODEL,
            temperature=TEMPERATURE_CHAT,
        )
        self.classifier_llm = ChatGroq(
            model=MODEL,
            temperature=TEMPERATURE_CLASSIFY,
        )
        # ChatMessageHistory: stores full human/AI exchange history.
        self.memory = ChatMessageHistory()
        # Pydantic model — validated state for the session
        self.state = SessionState()

    # -----------------------------------------------------------------------
    # Public entry point
    # -----------------------------------------------------------------------

    def handle_message(self, user_message: str) -> str:
        """
        Process one customer message and return the AI response.
        Saves the exchange to ConversationBufferMemory.
        """
        self.state.turn_count += 1

        # Step 1: Run escalation classifier before anything else
        escalation = self._check_escalation(user_message)
        if escalation.triggered and self.state.stage != Stage.ESCALATED:
            self.state.escalation = escalation
            self.state.stage = Stage.ESCALATED
            response = self._build_escalation_response(escalation)
            self._save_to_memory(user_message, response)
            return response

        # Step 2: Route to the correct stage handler
        if self.state.stage == Stage.ESCALATED:
            response = (
                "I've noted your message. A member of our team will be in touch shortly. "
                "Is there anything else I can help with in the meantime?"
            )
        elif self.state.stage == Stage.FAQ:
            response = self._handle_faq(user_message)
        elif self.state.stage == Stage.QUALIFICATION:
            response = self._handle_qualification(user_message)
        else:
            response = self._handle_faq(user_message)

        self._save_to_memory(user_message, response)
        return response

    def start_qualification(self) -> str:
        """Transition to qualification stage and return the first question."""
        self.state.stage = Stage.QUALIFICATION
        opening = (
            "I'd love to learn a bit more so I can point you in the right direction. "
            "What treatment are you interested in, or is there a specific concern you'd like to address?"
        )
        self._save_to_memory("[system: qualification started]", opening)
        return opening

    def generate_summary(self) -> dict:
        """
        Generate a structured JSON session summary.
        Uses the classifier LLM (temp=0) for deterministic output.
        """
        self.state.stage = Stage.SUMMARY
        history = self._get_history_text()

        messages = [
            SystemMessage(content=SUMMARY_PROMPT),
            HumanMessage(content=f"Conversation history:\n\n{history}"),
        ]
        raw = self.classifier_llm.invoke(messages).content.strip()

        return self._parse_json_response(raw, fallback={"raw_summary": raw})

    # -----------------------------------------------------------------------
    # Stage 1: FAQ (RAG-grounded)
    # -----------------------------------------------------------------------

    def _handle_faq(self, user_message: str) -> str:
        """
        Retrieve relevant SOP chunks via FAISS, inject into a
        constrained prompt, and return a grounded LLM response.
        """
        sop_context = retrieve_context(user_message, k=4)
        history_text = self._get_history_text(last_n=6)

        messages = [
            SystemMessage(content=SYSTEM_PROMPT_FAQ),
            HumanMessage(content=(
                f"=== RELEVANT SOP CONTEXT (answer ONLY from this) ===\n"
                f"{sop_context}\n\n"
                f"=== CONVERSATION SO FAR ===\n"
                f"{history_text}\n\n"
                f"=== CUSTOMER MESSAGE ===\n"
                f"{user_message}"
            )),
        ]

        response = self.llm.invoke(messages).content.strip()

        # Track consecutive unanswered questions
        if (
            "don't have that information" in response.lower()
            or "connect you with our team" in response.lower()
        ):
            self.state.unanswered_count += 1
            if self.state.unanswered_count >= 2:
                # Auto-escalate: code-level safety net (no LLM needed)
                self.state.escalation = EscalationEvent(
                    triggered=True,
                    reason="AI could not answer 2 consecutive questions from SOP",
                    category="low_confidence",
                )
                self.state.stage = Stage.ESCALATED
                response += (
                    "\n\nAs I've been unable to help with a couple of your questions, "
                    "I'd like to connect you with one of our team members who can give "
                    "you the full picture. Would you like me to arrange that?"
                )
        else:
            self.state.unanswered_count = 0  # reset on successful answer

        return response

    # -----------------------------------------------------------------------
    # Stage 2: Lead Qualification
    # -----------------------------------------------------------------------

    def _handle_qualification(self, user_message: str) -> str:
        """
        Advance through the 3-step qualification flow.
        Answers are stored in self.state.lead (Pydantic LeadProfile).
        """
        step = self.state.qualification_step

        if step == 0:
            self.state.lead.service_interest = user_message
            self.state.lead.answers["service_interest"] = user_message
            self.state.qualification_step = 1
            return "Have you had any aesthetic treatments before, or would this be your first time with us?"

        elif step == 1:
            self.state.lead.experience_level = user_message
            self.state.lead.answers["experience_level"] = user_message
            self.state.qualification_step = 2
            return "Are you looking to book in the next week or two, or are you still in the research phase?"

        elif step == 2:
            self.state.lead.purchase_intent = user_message
            self.state.lead.answers["purchase_intent"] = user_message
            self.state.lead.qualification_complete = True
            self.state.qualification_step = 3
            self.state.stage = Stage.FAQ  # return to FAQ after qualification

            # Generate a personalised next-step recommendation
            sop_context = retrieve_context(
                f"{self.state.lead.service_interest} consultation booking", k=3
            )
            messages = [
                SystemMessage(content=SYSTEM_PROMPT_FAQ),
                HumanMessage(content=(
                    f"=== RELEVANT SOP CONTEXT ===\n{sop_context}\n\n"
                    f"=== QUALIFICATION SUMMARY ===\n"
                    f"Service interest: {self.state.lead.service_interest}\n"
                    f"Experience: {self.state.lead.experience_level}\n"
                    f"Intent: {self.state.lead.purchase_intent}\n\n"
                    f"=== TASK ===\n"
                    f"Warmly acknowledge their answers and suggest one clear next step "
                    f"(e.g. book a free consultation, send booking link). "
                    f"Keep to 3 sentences. Use only SOP information."
                )),
            ]
            return self.llm.invoke(messages).content.strip()

        else:
            # Qualification complete — fall back to FAQ
            self.state.stage = Stage.FAQ
            return self._handle_faq(user_message)

    # -----------------------------------------------------------------------
    # Stage 3: Escalation detection
    # -----------------------------------------------------------------------

    def _check_escalation(self, user_message: str) -> EscalationEvent:
        """
        Run dedicated zero-temperature classifier.
        Returns a validated EscalationEvent (Pydantic model).
        """
        history_text = self._get_history_text(last_n=4)

        messages = [
            SystemMessage(content=ESCALATION_CLASSIFIER_PROMPT),
            HumanMessage(content=(
                f"Recent conversation:\n{history_text}\n\n"
                f"Latest customer message: {user_message}"
            )),
        ]

        raw = self.classifier_llm.invoke(messages).content.strip()
        result = self._parse_json_response(raw, fallback={"escalate": False})

        return EscalationEvent(
            triggered=bool(result.get("escalate", False)),
            reason=result.get("reason", ""),
            category=result.get("category", "none"),
            confidence=float(result.get("confidence", 0.0)),
        )

    def _build_escalation_response(self, escalation: EscalationEvent) -> str:
        """Return a category-appropriate empathetic escalation message."""
        category = escalation.category

        responses = {
            "sentiment": (
                "I'm really sorry to hear you're feeling this way — that's completely understandable. "
                "I want to make sure you get the right support, so I'd like to connect you with one of "
                "our team members directly. They'll be able to help you properly. "
                "Would you like me to arrange for someone to reach out to you?"
            ),
            "complaint": (
                "I'm sorry to hear you've had a difficult experience. This is something our team "
                "will want to address personally and with care. I'll flag this for a team member "
                "to follow up with you as a priority. Could I take your preferred contact method?"
            ),
            "medical": (
                "That's a great question, and it's one our practitioners are best placed to answer "
                "accurately and safely. I wouldn't want to give you anything other than the most "
                "reliable information. Would you like me to connect you with one of our clinical team?"
            ),
            "pricing_negotiation": (
                "I completely understand — pricing is important! That's a conversation best had with "
                "our team directly, as they can talk you through all available options. Would you like "
                "me to arrange for someone to give you a call or message you on WhatsApp?"
            ),
            "explicit_request": (
                "Of course! I'll make sure a member of our team gets in touch with you. "
                "They'll be able to help you with everything you need. "
                "Is WhatsApp or a phone call easier for you?"
            ),
        }

        return responses.get(category, (
            "I want to make sure you get the best possible support on this. "
            "Let me connect you with one of our team members who can help you directly. "
            "Someone will be in touch shortly — is there anything else I can assist with in the meantime?"
        ))

    # -----------------------------------------------------------------------
    # Memory helpers
    # -----------------------------------------------------------------------

    def _save_to_memory(self, human: str, ai: str) -> None:
        self.memory.add_user_message(human)
        self.memory.add_ai_message(ai)

    def _get_history_text(self, last_n: int = 20) -> str:
        """Return recent conversation history as a labelled plain-text string."""
        messages = self.memory.messages
        if not messages:
            return "(No previous conversation)"

        recent = messages[-(last_n * 2):] if len(messages) > last_n * 2 else messages
        lines = []
        for msg in recent:
            role = "Customer" if isinstance(msg, HMsg) else "Bloom"
            lines.append(f"{role}: {msg.content}")
        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # Utility
    # -----------------------------------------------------------------------

    @staticmethod
    def _parse_json_response(raw: str, fallback: dict) -> dict:
        """
        Safely parse a JSON string from an LLM response.
        Falls back to regex extraction if the model adds prose around the JSON.
        Returns `fallback` dict if all parsing fails.
        """
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass
        return fallback