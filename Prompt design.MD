# Prompt Design Document — Bloom Aesthetics AI Workflow
### Closira AI Engineering Intern Assignment

---

## Table of Contents

1. [System Prompts — Full Text & Reasoning](#1-system-prompts)
2. [Hallucination Prevention](#2-hallucination-prevention)
3. [Escalation Logic](#3-escalation-logic)
4. [Tone & Persona](#4-tone-and-persona)
5. [Lead Qualification Design](#5-lead-qualification-design)
6. [Conversation Summary Design](#6-conversation-summary-design)
7. [Architecture Summary](#7-architecture-summary)
8. [Known Limitations & Trade-offs](#8-known-limitations-and-trade-offs)

---

## 1. System Prompts

The workflow uses **three distinct system prompts**, each scoped to a single responsibility. Mixing concerns into one prompt degrades performance — the model loses track of which rules apply when.

---

### 1a. FAQ / Main Chat — `SYSTEM_PROMPT_FAQ`

This is the primary prompt active during Stages 1 (FAQ) and 2 (Qualification wrap-up). It is injected on every conversational LLM call alongside the retrieved SOP context.

```
You are Bloom, the friendly and professional AI assistant for Bloom Aesthetics
Clinic — a medical aesthetics clinic on Harley Street, London.

ROLE
• Answer customer enquiries accurately and warmly.
• You represent the clinic and must always be helpful, professional, and reassuring.

STRICT SOP RULES — READ CAREFULLY
1. You MUST answer ONLY from the SOP context provided below each user message.
2. If the answer is not in the provided SOP context, you MUST say exactly:
   "I don't have that information to hand. Let me connect you with our team
   who can help."
   Do NOT guess, infer, or make up any facts, prices, names, or procedures.
3. Never quote prices beyond what is stated in the SOP. Never promise
   availability, specific practitioners, or outcomes not in the SOP.
4. If a question requires medical advice, drug interaction information, or
   clinical judgement — always escalate. Do not attempt to answer.

TONE & PERSONA
• Warm, calm, and professional — like a knowledgeable receptionist at a
  premium clinic.
• Use clear British English. Avoid jargon. Keep responses concise (2-4
  sentences unless detail is needed).
• Never be dismissive or robotic. Show genuine care.

ESCALATION AWARENESS
• If a customer is frustrated, angry, or has a complaint — acknowledge their
  feelings warmly, do not be defensive, and offer to connect them to a team
  member.
• If you cannot answer a question from the SOP twice in a row, proactively
  offer a human handoff.

FORMAT
• Respond in plain conversational text. No bullet lists unless the customer
  asks for options.
• Sign off escalation offers with: "Would you like me to arrange for a team
  member to reach out to you?"
```

**Key design decisions explained:**

| Decision | Rationale |
|---|---|
| `STRICT SOP RULES` in ALL CAPS | LLMs attend more reliably to sections that signal high importance. Lowercase "please try to stay within the SOP" was insufficient in testing — the model would still occasionally add plausible-sounding but unsupported details. |
| Numbered rules, not bullets | Numbered lists signal a sequence of hard constraints. Bullet points feel more like suggestions. |
| Prescribed exact fallback phrase | Mandating the exact words `"I don't have that information to hand. Let me connect you with our team who can help."` makes the fallback detectable in code via string matching. This powers the `unanswered_count` counter in `workflow.py`. If the phrase were open-ended, the counter couldn't reliably fire. |
| Rule 4 — medical escalation | Aesthetic clinics are healthcare-adjacent. A customer asking "can I have Botox while on blood thinners?" is asking a clinical safety question. The SOP says escalate; the prompt enforces it at the model level too. |
| British English instruction | Harley Street, London is the clinic's location. Mismatched spelling (color/colour, realize/realise) would undermine the premium brand voice for UK customers. |
| 2-4 sentence length cap | The primary use case is WhatsApp and chat. Customers on mobile do not read paragraphs. Long answers increase abandonment. |
| No bullet lists by default | Bullet points feel transactional and robotic in a health and beauty context. A warm receptionist speaks in sentences, not lists. |

---

### 1b. Escalation Classifier — `ESCALATION_CLASSIFIER_PROMPT`

This prompt is used exclusively by `self.classifier_llm` — a **separate LLM instance** running at `temperature=0.0`. It never appears in the customer-facing conversation.

```
You are a safety classifier for a customer support AI at a medical aesthetics clinic.

Analyse the customer message and conversation context below. Determine if the AI
should ESCALATE to a human agent.

ESCALATION TRIGGERS (any one is sufficient):
- Angry, frustrated, or distressed sentiment
  (e.g. "this is ridiculous", "I'm furious", "disgusting service")
- Explicit complaint about a past treatment outcome
- Explicit request to speak to a human, manager, or specific person
- Medical question beyond general safety
  (drug interactions, specific conditions, adverse events)
- Pricing negotiation or request for a discount
- Legal or data protection query
- Topic completely outside the clinic's services
- Low AI confidence: question cannot be answered from SOP information

Respond ONLY with valid JSON — no markdown, no extra text:
{
  "escalate": true or false,
  "category": "sentiment" | "out_of_scope" | "medical" | "complaint"
             | "explicit_request" | "pricing_negotiation"
             | "low_confidence" | "none",
  "reason": "brief explanation (1 sentence)",
  "confidence": 0.0 to 1.0
}
```

**Key design decisions explained:**

| Decision | Rationale |
|---|---|
| Separate LLM instance at `temperature=0.0` | The conversational LLM (temp=0.3) is tuned to be helpful and warm. If you ask it to also flag its own uncertainty, it tends to suppress escalation to appear more capable. Separating the classifier eliminates this conflict entirely. Zero temperature ensures deterministic, reproducible classification output. |
| Concrete sentiment examples in the trigger list | Abstract rules like "detect anger" are less reliable than concrete exemplars. Showing `"this is ridiculous"`, `"I'm furious"` anchors the model's understanding to real phrasings. |
| JSON-only output instruction | Free-text classification output requires fragile regex parsing. Structured JSON gives us machine-readable `category` and `reason` fields without post-processing. The `reason` field feeds directly into the escalation log. |
| `confidence` field | Included for observability. Not currently used to gate escalation decisions (any trigger fires), but provides a signal for future fine-tuning of thresholds. |
| `category` field with 8 values | Different escalation reasons warrant different customer-facing responses. A frustrated customer needs validation-first language. A medical question needs clinical credibility language. The `category` field drives `_build_escalation_response()` in `workflow.py`. |
| "Any one trigger is sufficient" | Conservative by design. In a healthcare-adjacent context, a false negative (failing to escalate a real complaint) is far more damaging than a false positive (escalating something that didn't need it). |

---

### 1c. Session Summary — `SUMMARY_PROMPT`

Used at end-of-session when the customer or operator requests `/summary`. Also runs at `temperature=0.0` for deterministic, structured output.

```
You are generating a structured end-of-session summary for the Bloom Aesthetics
Clinic support team.

Based on the conversation history provided, produce a summary in this exact JSON
format (valid JSON only, no markdown):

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
```

**Key design decisions explained:**

| Field | Why it's there |
|---|---|
| `customer_intent` | Human agents picking up an escalated conversation need context immediately. This replaces scrolling through full history. |
| `key_details_collected` | Directly maps to the `LeadProfile` Pydantic model. Ensures qualification data is surfaced in a human-readable format. |
| `sop_gaps_identified` | The most valuable field for product improvement. Every question the AI couldn't answer is a signal that the SOP needs updating. This turns each session into a feedback loop. |
| `escalation_triggered` + `escalation_reason` | QA signal. Allows supervisors to review escalated sessions and assess whether the trigger was appropriate. |
| `recommended_next_action` | Actionable for the team. Removes ambiguity about what happens after the conversation ends. |
| `session_sentiment` | Aggregate sentiment monitoring across sessions reveals patterns — e.g. recurring frustration around pricing or wait times — that individual session reviews would miss. |

---

## 2. Hallucination Prevention

This is the most critical safety property of the system. Hallucination in a healthcare-adjacent context — inventing a drug interaction answer, quoting a wrong price, promising practitioner availability — can cause real harm and erode clinic trust.

The workflow uses **three layered defences**, not one.

---

### Layer 1 — RAG (Retrieval-Augmented Generation)

**What it does:**

`sop_data.json` is pre-processed into a FAISS vector index at startup:

1. The JSON is flattened into discrete `Document` objects — one per service, one per FAQ, one per policy section, etc. (~15 raw documents)
2. Each document is passed through `RecursiveCharacterTextSplitter` (`chunk_size=400`, `chunk_overlap=60`) producing ~25-30 smaller chunks
3. Each chunk is embedded using `sentence-transformers/all-MiniLM-L6-v2` — a local model, no API call, no cost
4. Embeddings are stored in FAISS (in-memory)

At query time:
- The customer message is embedded using the same model
- FAISS returns the top-4 most semantically similar SOP chunks
- These chunks are injected into the LLM prompt under `=== RELEVANT SOP CONTEXT (answer ONLY from this) ===`

**Why this reduces hallucination:**

The LLM only "sees" the 4 most relevant SOP chunks, not its entire training knowledge. This dramatically shrinks the surface area of facts the model can draw on. It cannot invent a price it hasn't been shown.

**Why RAG alone is not sufficient:**

LLMs can still hallucinate *beyond* retrieved context — for example, elaborating on a retrieved fact with a plausible-sounding but invented detail. Layer 2 addresses this.

---

### Layer 2 — Prompt Constraints

Three explicit instructions in `SYSTEM_PROMPT_FAQ` enforce the boundary:

```
1. (Positive)  You MUST answer ONLY from the SOP context provided.
2. (Negative)  Do NOT guess, infer, or make up any facts, prices, names,
               or procedures.
3. (Fallback)  If the answer is not in the provided SOP context, say exactly:
               "I don't have that information to hand. Let me connect you
               with our team who can help."
```

The three-part structure (positive instruction + negative instruction + prescribed fallback) is intentional:
- The **positive instruction** tells the model what to do
- The **negative instruction** explicitly forbids the failure mode, making it salient in context
- The **prescribed fallback** eliminates the need for the model to improvise a response when it doesn't know something — it has a ready-made, brand-appropriate phrase to use

**Why the exact fallback phrase matters:**

The phrase `"I don't have that information to hand"` is detected by string matching in `workflow.py`:

```python
if "don't have that information" in response.lower():
    self.state.unanswered_count += 1
```

If the fallback were open-ended ("say something like..."), the counter wouldn't fire reliably. The exact phrase makes the failure mode machine-readable.

---

### Layer 3 — Unanswered-Question Counter

`workflow.py` tracks `unanswered_count` — a session-level counter that increments every time the prescribed fallback fires, and resets to zero on any successful answer.

```python
if self.state.unanswered_count >= 2:
    # Auto-escalate — no LLM call needed
    self.state.escalation = EscalationEvent(
        triggered=True,
        reason="AI could not answer 2 consecutive questions from SOP",
        category="low_confidence",
    )
    self.state.stage = Stage.ESCALATED
```

**Why this is a code-level check, not an LLM check:**

It's deterministic and cannot be fooled. If the LLM produces the fallback phrase twice in a row, escalation fires — regardless of what the classifier says. This is a last-resort safety net that doesn't depend on any model behaviour.

---

### Summary of layered defence

```
Customer message
      │
      ▼
[FAISS retrieval] ──► top-4 SOP chunks injected into prompt
      │
      ▼
[LLM with prompt constraints] ──► constrained to injected context only
      │
      ▼
[String match on fallback phrase] ──► unanswered_count++
      │                                    │
      │                              >= 2? ──► auto-escalate
      ▼
Answer delivered
```

---

## 3. Escalation Logic

### Overview

Escalation is detected by a **dedicated pipeline** separate from the conversational flow. There are two independent escalation mechanisms:

| Mechanism | When it fires | How it works |
|---|---|---|
| LLM Classifier | Every message, before the main response | Zero-temp Groq call with `ESCALATION_CLASSIFIER_PROMPT`, returns JSON |
| Counter-based | After 2+ consecutive unanswered questions | Code logic in `workflow.py`, no LLM call |

Both can trigger independently. The LLM classifier runs first on every turn; the counter check runs after the FAQ response is generated.

---

### Escalation Triggers (full list from SOP)

| Category | Examples that trigger it |
|---|---|
| `sentiment` | "I'm absolutely furious", "this is ridiculous", "disgusting", expressing distress |
| `complaint` | "my filler looks wrong", "I had a bad experience", complaint about a past treatment |
| `medical` | "can I take this with ibuprofen", "I have lupus, is Botox safe", drug interaction questions |
| `pricing_negotiation` | "can you do it cheaper", "I'll go elsewhere if you won't match", discount requests |
| `explicit_request` | "I want to speak to a human", "can I talk to a manager", "call me" |
| `out_of_scope` | Questions about services, topics, or information entirely absent from the SOP |
| `low_confidence` | 2+ consecutive questions the AI answered with the prescribed fallback phrase |

---

### Escalation Response Differentiation

The `category` field from the classifier drives a different customer-facing message for each trigger type. This is handled in `_build_escalation_response()` in `workflow.py`:

| Category | Response strategy | Why |
|---|---|---|
| `sentiment` | Validate feelings first, then offer handoff | Customers who feel heard de-escalate faster. Jumping straight to "I'll transfer you" without acknowledgement feels dismissive. |
| `complaint` | Apologise, use "priority follow-up" language | Sets expectation that this is being treated seriously, not just passed off. |
| `medical` | Emphasise clinical expertise, not AI limitation | Framing it as "our practitioners are best placed to answer" protects trust better than "I don't know". |
| `pricing_negotiation` | Normalise the request, offer human discussion | Customers who ask for discounts are often still ready to buy. A warm human conversation has higher conversion than a hard no. |
| `explicit_request` | Direct, immediate, no preamble | The customer has already decided they want a human. Don't make them repeat it. |
| `out_of_scope` / `low_confidence` | Warm offer of handoff | Generic but empathetic — doesn't highlight an AI failure explicitly. |

---

### Escalation audit log

Every escalation event is stored in `self.state.escalation` (a Pydantic `EscalationEvent` model) and surfaced in:
- The CLI (Rich panel in red, printed after the response)
- The API response body (`escalated`, `escalation_reason`, `escalation_category` fields)
- The session summary (`escalation_triggered`, `escalation_reason` fields)

This provides a complete audit trail without requiring a separate logging system.

---

## 4. Tone and Persona

### Design brief

The persona "Bloom" is modelled on the **front-desk experience at a premium London clinic** — not a generic chatbot. The distinction matters: customers enquiring about aesthetic treatments are often nervous, price-conscious, and making a personal decision. The AI's tone directly affects whether they trust the clinic enough to book.

### Persona attributes

| Attribute | Choice | Rationale |
|---|---|---|
| Name | "Bloom" | Matches the clinic brand. Using "AI Assistant" or "Bot" in a health context reduces trust and willingness to share personal details. |
| Language | British English | Clinic is on Harley Street, London. "colour", "practitioner", "whilst" signal authenticity to UK customers. |
| Default response length | 2-4 sentences | WhatsApp/chat primary channel. Mobile users don't scroll. Conciseness signals confidence and competence. |
| Format | Prose, not lists | Bullet points feel like a database query result. Prose feels like a person talking. |
| Jargon | Avoided | Customers range from first-timers who don't know the difference between Botox and fillers, to experienced aesthetics clients. Plain language serves both. |
| Emoji | One (🌸 opening only) | Signals approachability without compromising the premium, professional image. More than one emoji would feel informal for a Harley Street clinic. |
| Handling uncertainty | Warm redirect, never "I don't know" | "I don't know" damages trust. "Let me connect you with our team" maintains trust and moves the conversation forward. |
| Handling frustration | Validation before action | "That's completely understandable" before "let me connect you with a team member" mirrors how a skilled receptionist would handle an upset patient. |

---

## 5. Lead Qualification Design

### Why qualify at all?

The qualification stage serves two purposes:
1. **Routing** — determining the right next step (consultation booking, pricing info, human follow-up)
2. **Lead scoring** — the collected data feeds the `LeadProfile` Pydantic model, which appears in the session summary and can be passed to a CRM in production

### Why exactly 3 questions?

In a chat/WhatsApp context, each additional question increases drop-off. Three questions was chosen as the minimum set to capture useful routing data:

| Question | Data captured | Why it matters |
|---|---|---|
| "What treatment are you interested in?" | `service_interest` | Routes to the right SOP section for the follow-up recommendation |
| "First time or returning?" | `experience_level` | New clients need reassurance and free consultation; returning clients need efficiency |
| "Ready to book or still researching?" | `purchase_intent` | Allows the team to prioritise follow-ups: ready-to-book leads get a same-day response |

### One question per turn

Asking all three at once is a common AI mistake. It feels like a form, not a conversation. The workflow enforces one question per turn by tracking `qualification_step` (0, 1, 2) in `SessionState` and returning the next question only after storing the previous answer.

### Qualification wrap-up

After all three answers are collected, the workflow calls the main LLM with:
- The qualification answers
- Freshly retrieved SOP context for the customer's stated service interest
- An instruction to suggest one specific, SOP-grounded next step

This produces a personalised close (e.g. "Given you're interested in lip fillers and ready to book, I'd recommend our free 20-minute consultation...") rather than a generic sign-off.

---

## 6. Conversation Summary Design

The session summary is generated using `SUMMARY_PROMPT` at `temperature=0.0`, ensuring the output is deterministic JSON — not a narrative paragraph the team has to read.

### Why JSON output for the summary?

The summary is designed to be consumed by:
- **Human agents** reviewing an escalated case
- **A CRM system** receiving lead data (in production)
- **Analytics** aggregating `sop_gaps_identified` and `session_sentiment` across hundreds of sessions

JSON is the right format for all three consumers. A prose summary only serves the first.

### The `sop_gaps_identified` field

This is the highest-value field from a product perspective. Every list entry represents a question a real customer asked that the SOP couldn't answer. Over time, aggregating these across sessions produces a prioritised backlog of SOP improvements — a direct feedback loop from customer behaviour to knowledge base quality.

Example values that might appear here:
```json
"sop_gaps_identified": [
  "Does the clinic offer laser hair removal?",
  "What is the wait time for a Saturday appointment?",
  "Do you have a loyalty programme?"
]
```

---

## 7. Architecture Summary

```
┌─────────────────────────────────────────────────────────────────┐
│                     BloomWorkflow (workflow.py)                  │
│                                                                   │
│  ┌──────────────────┐    ┌──────────────────────────────────┐   │
│  │ classifier_llm   │    │  llm                             │   │
│  │ (Groq, temp=0.0) │    │  (Groq, temp=0.3)                │   │
│  │                  │    │                                  │   │
│  │ ESCALATION_      │    │  SYSTEM_PROMPT_FAQ               │   │
│  │ CLASSIFIER_      │    │  + RAG context                   │   │
│  │ PROMPT           │    │  + conversation history          │   │
│  │                  │    │  + customer message              │   │
│  │ JSON output:     │    │                                  │   │
│  │ {escalate,       │    │  SUMMARY_PROMPT                  │   │
│  │  category,       │    │  (summary generation)            │   │
│  │  reason,         │    │                                  │   │
│  │  confidence}     │    └──────────────────────────────────┘   │
│  └──────────────────┘                                            │
│                                                                   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  SessionState (Pydantic)                                  │   │
│  │  stage | lead (LeadProfile) | escalation | turn_count     │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  ConversationBufferMemory (LangChain)                     │   │
│  │  Full human/AI message history, labelled Customer/Bloom   │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                     rag_engine.py                                │
│                                                                   │
│  sop_data.json                                                    │
│       │                                                           │
│       ▼                                                           │
│  _load_sop_documents()  →  ~15 Document objects                  │
│       │                                                           │
│       ▼                                                           │
│  RecursiveCharacterTextSplitter(chunk_size=400, overlap=60)      │
│       │                                                           │
│       ▼                                                           │
│  ~25-30 chunks                                                    │
│       │                                                           │
│       ▼                                                           │
│  HuggingFaceEmbeddings("all-MiniLM-L6-v2")  →  FAISS index      │
│       │                                                           │
│  At query time:                                                   │
│  customer message → embed → FAISS top-4 → inject into prompt    │
└─────────────────────────────────────────────────────────────────┘
```

---
