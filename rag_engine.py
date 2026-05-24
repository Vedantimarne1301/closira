"""
rag_engine.py
-------------
Builds a FAISS vector store from sop_data.json and exposes a
retriever for grounded, SOP-only answers.

Strategy:
  - Flatten sop_data.json into coarse Documents (one per section).
  - Run them through RecursiveCharacterTextSplitter (langchain-text-splitters)
    so long sections are split into retrieval-friendly chunks.
  - Embed with HuggingFace sentence-transformers (all-MiniLM-L6-v2).
    Fully local — no OpenAI key needed for embeddings.
  - Store in FAISS (in-memory; no server required).
  - Return top-k chunks at query time so the LLM only sees relevant
    SOP context, preventing hallucination.
"""

import json
from pathlib import Path
from typing import List

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

SOP_PATH = Path(__file__).parent / "sop_data.json"

# Splitter: keeps chunks small enough for precise retrieval.
# chunk_overlap ensures context isn't lost at boundaries.
_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=60,
    separators=["\n\n", "\n", ". ", " "],
)


# ---------------------------------------------------------------------------
# 1.  JSON → coarse LangChain Documents
# ---------------------------------------------------------------------------

def _load_sop_documents() -> List[Document]:
    """
    Parse sop_data.json and convert every meaningful section into a
    Document. These are then split by _splitter below.
    """
    with open(SOP_PATH, "r", encoding="utf-8") as f:
        sop = json.load(f)

    docs: List[Document] = []

    # -- Business overview --------------------------------------------------
    biz = sop["business"]
    hours = biz["hours"]
    docs.append(Document(
        page_content=(
            f"Business: {biz['name']}. {biz['tagline']}\n"
            f"Address: {biz['address']}\n"
            f"Phone: {biz['phone']} | Email: {biz['email']}\n"
            f"Website: {biz['website']} | WhatsApp: {biz['whatsapp']}\n"
            f"Opening hours: Monday-Saturday {hours['monday_to_saturday']}. "
            f"Sunday: {hours['sunday']}. Bank holidays: {hours['bank_holidays']}."
        ),
        metadata={"section": "business_overview"}
    ))

    # -- Services (one Document per service for clean retrieval) ------------
    for svc in sop["services"]:
        parts = [f"Service: {svc['name']}.", svc.get("description", "")]

        if "starting_price" in svc:
            parts.append(
                f"Price: from £{svc['starting_price']} {svc.get('currency', 'GBP')}."
            )
        elif "price" in svc:
            price_val = svc["price"]
            parts.append(
                f"Price: {'Free' if price_val == 0 else f'£{price_val}'}."
            )

        for field in [
            ("price_notes",         lambda v: v),
            ("areas_treated",       lambda v: "Areas treated: " + ", ".join(v) + "."),
            ("duration",            lambda v: f"Session duration: {v}."),
            ("downtime",            lambda v: f"Downtime: {v}"),
            ("results_onset",       lambda v: f"Results visible: {v}."),
            ("results_duration",    lambda v: f"Results last: {v}."),
            ("contraindications",   lambda v: f"Not suitable for: {v}"),
            ("aftercare",           lambda v: f"Aftercare: {v}"),
            ("notes",               lambda v: v),
            ("sessions_recommended",lambda v: f"Recommended sessions: {v}."),
        ]:
            key, fmt = field
            if key in svc:
                parts.append(fmt(svc[key]))

        docs.append(Document(
            page_content=" ".join(parts),
            metadata={"section": "service", "service_name": svc["name"]}
        ))

    # -- FAQs (one Document per FAQ) ----------------------------------------
    for faq in sop["faqs"]:
        docs.append(Document(
            page_content=f"Q: {faq['question']}\nA: {faq['answer']}",
            metadata={"section": "faq"}
        ))

    # -- Booking policy -----------------------------------------------------
    booking = sop["booking"]
    docs.append(Document(
        page_content=(
            f"Booking methods: {', '.join(booking['methods'])}.\n"
            f"Cancellation policy: {booking['cancellation_policy']}\n"
            f"Deposit: {booking['deposit']}\n"
            f"Confirmation: {booking['confirmation']}\n"
            f"New clients: {booking['new_client_process']}\n"
            f"Waitlist: {booking['waitlist']}"
        ),
        metadata={"section": "booking"}
    ))

    # -- Team ---------------------------------------------------------------
    team = sop["team"]
    docs.append(Document(
        page_content=(
            f"Team: {team['overview']} "
            f"{team['lead_practitioner']} {team['note']}"
        ),
        metadata={"section": "team"}
    ))

    # -- Escalation rules ---------------------------------------------------
    esc = sop["escalation_rules"]
    docs.append(Document(
        page_content=(
            "Escalation rules - always escalate for: "
            + "; ".join(esc["always_escalate"])
            + f". Sentiment rule: {esc['sentiment_escalation']}"
        ),
        metadata={"section": "escalation_rules"}
    ))

    # -- Policies -----------------------------------------------------------
    policies = sop["policies"]
    docs.append(Document(
        page_content=(
            f"Privacy policy: {policies['privacy']}\n"
            f"Refund policy: {policies['refunds']}\n"
            f"Patch test policy: {policies['patch_test']}\n"
            f"Photography policy: {policies['photography']}"
        ),
        metadata={"section": "policies"}
    ))

    return docs


# ---------------------------------------------------------------------------
# 2.  Split documents into retrieval-sized chunks
# ---------------------------------------------------------------------------

def _split_documents(docs: List[Document]) -> List[Document]:
    """
    Use RecursiveCharacterTextSplitter to break long Documents into
    smaller chunks while preserving metadata.
    """
    return _splitter.split_documents(docs)


# ---------------------------------------------------------------------------
# 3.  Build / return the FAISS retriever
# ---------------------------------------------------------------------------

_vector_store: FAISS | None = None   # module-level cache; built once per process


def build_retriever(k: int = 4):
    """
    Build (once) and return a LangChain retriever backed by FAISS.
    Uses HuggingFace sentence-transformers for embeddings — fully local,
    no API key required.

    Parameters
    ----------
    k : int
        Number of top chunks to return per query.
    """
    global _vector_store

    if _vector_store is None:
        print("[RAG] Loading sentence-transformer model (first run may take ~30s)...")

        # all-MiniLM-L6-v2: small (80MB), fast, good semantic quality
        embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        raw_docs = _load_sop_documents()
        chunks = _split_documents(raw_docs)
        _vector_store = FAISS.from_documents(chunks, embeddings)

        print(f"[RAG] Vector store ready: {len(raw_docs)} sections -> {len(chunks)} chunks.")

    return _vector_store.as_retriever(search_kwargs={"k": k})


def retrieve_context(query: str, k: int = 4) -> str:
    """
    Retrieve top-k SOP chunks relevant to `query` and return them
    as a single formatted string ready to inject into an LLM prompt.
    """
    retriever = build_retriever(k=k)
    docs = retriever.invoke(query)

    if not docs:
        return "No relevant SOP information found."

    parts = []
    for i, doc in enumerate(docs, 1):
        section = doc.metadata.get("section", "general")
        parts.append(f"[SOP chunk {i} - {section}]\n{doc.page_content}")

    return "\n\n".join(parts)