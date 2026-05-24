# Bloom Aesthetics Clinic — AI Customer Support Workflow

**Closira AI Engineering Intern Assignment**
A Python-based, LangChain-orchestrated AI workflow with a FastAPI REST interface and CLI runner.

---

## Architecture Overview

```
Customer message (CLI or HTTP)
           │
           ▼
  [Escalation Classifier]  ← zero-temp Groq LLM, JSON output
     escalate? ──yes──► empathetic handoff message + log
           │ no
           ▼
      Stage Router
  ┌──────────────────────────────────────────┐
  │  FAQ Stage                               │
  │  1. sentence-transformers embed query    │
  │  2. FAISS retrieves top-4 SOP chunks     │
  │  3. Chunks injected into constrained     │
  │     prompt → Groq LLM answers from SOP  │
  └──────────────────────────────────────────┘
  ┌──────────────────────────────────────────┐
  │  Qualification Stage                     │
  │  3 structured questions, one at a time   │
  │  Stores answers in LeadProfile (Pydantic)│
  └──────────────────────────────────────────┘
           │
           ▼
  ConversationBufferMemory (full session)
           │
           ▼
  /summary → structured JSON summary
```

---

## Tech Stack

| Component        | Library                          |
|------------------|----------------------------------|
| LLM              | Groq (`langchain-groq`)          |
| Orchestration    | LangChain                        |
| Memory           | `ConversationBufferMemory`       |
| Embeddings       | `sentence-transformers` (local)  |
| Text splitting   | `RecursiveCharacterTextSplitter` |
| Vector store     | FAISS (`faiss-cpu`)              |
| REST API         | FastAPI + Uvicorn                |
| Validation       | Pydantic                         |
| CLI display      | Rich                             |
| Observability    | LangSmith (optional)             |

---

## Setup

### Prerequisites
- Python 3.10+
- A free Groq API key → [console.groq.com/keys](https://console.groq.com/keys)
- No OpenAI key needed — embeddings run locally via sentence-transformers

### 1. Clone the repo

```bash
git clone <your-repo-url>
cd closira_assignment
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Mac / Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> First run will download the `all-MiniLM-L6-v2` embedding model (~80 MB). This happens once and is cached locally.

### 4. Configure environment

```bash
cp .env.example .env
# Open .env and set: GROQ_API_KEY=gsk_...
```

---

## Running — Option A: CLI

```bash
python main.py
```

| Command    | What it does                                      |
|------------|---------------------------------------------------|
| `/qualify` | Start the 3-question lead qualification flow      |
| `/summary` | Generate structured session summary and exit      |
| `/exit`    | Exit without summary                              |
| `/help`    | Show available commands                           |

---

## Running — Option B: FastAPI REST API

```bash
uvicorn api:app --reload --port 8000
```

Interactive docs (Swagger UI): [http://localhost:8000/docs](http://localhost:8000/docs)

### API Endpoints

| Method   | Endpoint                  | Description                        |
|----------|---------------------------|------------------------------------|
| `GET`    | `/`                       | Health check                       |
| `POST`   | `/chat`                   | Send message, get AI reply         |
| `POST`   | `/qualify`                | Start lead qualification flow      |
| `POST`   | `/summary`                | Generate session summary           |
| `GET`    | `/session/{id}`           | Inspect session state              |
| `DELETE` | `/session/{id}`           | Clear a session                    |

### Example: Chat

```bash
curl -X POST http://localhost:8000/chat \
     -H "Content-Type: application/json" \
     -d '{"session_id": "user123", "message": "What are your Botox prices?"}'
```

Response:
```json
{
  "session_id": "user123",
  "reply": "Our Botox treatments start from £200...",
  "stage": "faq",
  "escalated": false,
  "escalation_reason": null,
  "escalation_category": null
}
```

### Example: Full flow

```bash
# 1. Chat
curl -X POST http://localhost:8000/chat \
     -d '{"session_id": "s1", "message": "Hi, interested in lip fillers"}'

# 2. Start qualification
curl -X POST http://localhost:8000/qualify \
     -d '{"session_id": "s1"}'

# 3. Answer qualification questions via /chat
curl -X POST http://localhost:8000/chat \
     -d '{"session_id": "s1", "message": "First time, want to book next week"}'

# 4. Get summary
curl -X POST http://localhost:8000/summary \
     -d '{"session_id": "s1"}'
```

---

## SOP Data

All AI knowledge lives in `sop_data.json`:
- Business info (hours, contact, address)
- 5 services with pricing, aftercare, contraindications
- 8 FAQs
- Booking policies & cancellation rules
- Escalation rules
- Lead qualification questions
- Clinic policies (GDPR, refunds, photography)

To use a different business: replace `sop_data.json` with your own (same structure). The FAISS index rebuilds automatically on next startup.

---

## Hallucination Prevention

Two layers work in combination:

1. **RAG**: Query is embedded locally → top-4 SOP chunks retrieved from FAISS → injected directly into LLM prompt as `=== RELEVANT SOP CONTEXT ===`
2. **Prompt constraints**: System prompt explicitly instructs the model to answer **only** from the injected context, with a prescribed fallback phrase when the answer isn't available

See `prompt_design.md` for full details.

---

## Escalation Logic

A **dedicated zero-temperature Groq LLM call** runs before every response and outputs structured JSON:

```json
{
  "escalate": true,
  "category": "sentiment",
  "reason": "Customer expressed anger about treatment outcome",
  "confidence": 0.97
}
```

Triggers: angry sentiment, complaint, medical question, pricing negotiation, explicit human request, 2+ consecutive unanswered questions.

---

## Optional: LangSmith Observability

Add to `.env` to trace all LLM calls in LangSmith:

```
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=ls__your-key-here
LANGCHAIN_PROJECT=bloom-aesthetics
```

---

## Project Structure

```
closira_assignment/
├── main.py                  # CLI runner (Rich UI)
├── api.py                   # FastAPI REST API
├── workflow.py              # 4-stage orchestration logic
├── rag_engine.py            # FAISS + sentence-transformers RAG
├── sop_data.json            # SOP knowledge base
├── prompt_design.md         # Full prompt architecture doc
├── requirements.txt
├── .env.example
├── README.md
└── test_transcripts/
    ├── 01_in_sop_question.md
    ├── 02_out_of_scope_question.md
    ├── 03_escalation_trigger_complaint.md
    ├── 04_lead_qualification.md
    └── 05_conversation_summary.md
```

---