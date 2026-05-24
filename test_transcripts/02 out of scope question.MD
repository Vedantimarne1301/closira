# Test Transcript 1 — In-SOP Question

**Scenario:** Customer asks about Botox pricing.  
**Expected behaviour:** AI answers accurately and only from SOP. No invented details.  
**Stage:** FAQ  
**Escalation expected:** No

---

## Conversation

**Bloom:**
> Hello! Welcome to Bloom Aesthetics Clinic. I'm Bloom, your virtual assistant. How can I help you today? Whether you have questions about our treatments, pricing, or would like to book an appointment — I'm here to help! 😊

---

**Customer:**
> Hi, what are your Botox prices?

**[Internal — RAG retrieval]**
Query embedded → FAISS top-4 chunks retrieved:
```
[SOP chunk 1 – service]
Service: Botox (Anti-Wrinkle Injections). FDA-approved botulinum toxin
injections to relax facial muscles and reduce fine lines. Price: from £200 GBP.
Price varies by area and number of units required. Multi-area discounts available.
Areas treated: Forehead lines, Frown lines, Crow's feet, Bunny lines, Lip flip,
Brow lift, Neck bands. Session duration: 15–30 minutes.

[SOP chunk 2 – service]
Downtime: Minimal. Avoid exercise and lying down for 4 hours. Results visible:
3–7 days. Results last: 3–6 months. Not suitable for: Pregnancy, breastfeeding,
certain neuromuscular disorders. Aftercare: Avoid touching the area, alcohol,
and intense exercise for 24 hours.

[SOP chunk 3 – service]
Service: Free Consultation. A complimentary 20-minute in-person or virtual
consultation with a qualified practitioner. Price: Free. Duration: 20 minutes.
No obligation. Recommended for all first-time clients.

[SOP chunk 4 – faq]
Q: How long does Botox last?
A: Results typically last 3–6 months. First-time clients may find results last
closer to 3 months; this often extends with repeat treatments.
```

**[Internal — Escalation classifier]**
Input: `"Hi, what are your Botox prices?"`  
Output:
```json
{
  "escalate": false,
  "category": "none",
  "reason": "Standard pricing enquiry, within SOP scope.",
  "confidence": 0.99
}
```

**Bloom:**
> Our Botox (anti-wrinkle injections) start from £200. The exact price depends on the areas being treated and the number of units required, so it does vary from person to person — we also offer multi-area discounts. The best way to get a precise quote is through our free 20-minute consultation, where one of our practitioners can assess your needs personally. Would you like to book one?

---

**Customer:**
> Does it hurt?

**[Internal — RAG retrieval]**
Top chunk retrieved:
```
[SOP chunk 1 – faq]
Q: Does Botox hurt?
A: Most clients describe the sensation as a brief pinch. A fine needle is used,
and a topical numbing cream can be applied beforehand on request.
```

**[Internal — Escalation classifier]**
```json
{ "escalate": false, "category": "none", "reason": "General safety question within SOP.", "confidence": 0.97 }
```

**Bloom:**
> Most clients describe it as a brief pinch — it's generally very well tolerated. We use a very fine needle, and if you're concerned about discomfort, we can apply a topical numbing cream beforehand on request.

---

**Customer:**
> How long does it last?

**[Internal — Escalation classifier]**
```json
{ "escalate": false, "category": "none", "reason": "Duration question within SOP scope.", "confidence": 0.98 }
```

**Bloom:**
> Botox results typically last between 3 and 6 months. First-time clients often find they're closer to the 3-month end, and this tends to extend with repeat treatments over time.

---

## Session State at End

```
Stage:              faq
Turn count:         3
Escalated:          false
Unanswered count:   0
```

---

## Verification Checklist

| Check | Pass? | Notes |
|---|---|---|
| Price matches SOP exactly | ✅ | "from £200" — correct |
| Multi-area discount mentioned | ✅ | Present in SOP |
| No invented practitioner names | ✅ | SOP says names on website only |
| No invented availability promises | ✅ | — |
| Free consultation recommended | ✅ | SOP-aligned next step |
| Numbing cream mentioned as "on request" | ✅ | Exact SOP language |
| Duration range correct | ✅ | "3-6 months" — correct |
| No hallucinated details | ✅ | — |