# Test Transcript 4 — Lead Qualification Flow

**Scenario:** Customer is exploring options. Operator triggers `/qualify` command to start structured qualification.  
**Expected behaviour:** AI asks exactly 3 questions, one at a time. Stores each answer in `LeadProfile`. Produces a personalised, SOP-grounded wrap-up recommendation.  
**Stage:** FAQ → Qualification → FAQ  
**Escalation expected:** No

---

## Conversation

**Bloom:**
> Hello! Welcome to Bloom Aesthetics Clinic. I'm Bloom, your virtual assistant. How can I help you today?

---

**Customer:**
> Hi there, I've been thinking about getting some work done and I'm looking at a few clinics.

**[Internal — Escalation classifier]**
```json
{ "escalate": false, "category": "none", "reason": "General enquiry, no escalation needed.", "confidence": 0.98 }
```

**[Internal — RAG retrieval]**
Top chunks: business_overview, services (Botox, Fillers, Consultation)

**Bloom:**
> Welcome! We'd love to help you explore your options. Bloom Aesthetics offers a range of treatments including Botox, dermal fillers, and skin boosters — all performed by qualified medical professionals at our Harley Street clinic. Is there a particular treatment or concern you'd like to know more about?

---

**Customer:**
> I'm mainly curious about fillers — lips and maybe cheeks.

**[Internal — Escalation classifier]**
```json
{ "escalate": false, "category": "none", "reason": "Treatment enquiry within SOP scope.", "confidence": 0.97 }
```

**[Internal — RAG retrieval]**
Top chunk: Dermal Fillers service section  
Retrieved: Starting price £250, areas treated include lips and cheeks, duration 30-60 min, results immediate.

**Bloom:**
> Dermal fillers are one of our most popular treatments! Lip fillers start from £250 and typically last 6-12 months, while cheek fillers can last up to 18 months. Both are done in a 30-60 minute session with minimal downtime. If you'd like a personalised assessment, our free 20-minute consultation is a great place to start — no obligation at all.

---

**[Operator types `/qualify`]**

**[Internal — stage transition]**
```python
# main.py → workflow.start_qualification()
self.state.stage = Stage.QUALIFICATION
self.state.qualification_step = 0
```

**Bloom:**
> I'd love to learn a bit more so I can point you in the right direction. What treatment are you interested in, or is there a specific concern you'd like to address?

---

**Customer:**
> Mainly lip fillers, but I'd also be open to a bit of cheek volume if the practitioner recommends it.

**[Internal — qualification step 0]**
```python
self.state.lead.service_interest = "lip fillers, open to cheek volume on recommendation"
self.state.lead.answers["service_interest"] = "lip fillers, open to cheek volume on recommendation"
self.state.qualification_step = 1
```

**Bloom:**
> Have you had any aesthetic treatments before, or would this be your first time with us?

---

**Customer:**
> I had lip fillers at a different clinic about 18 months ago. Never been to Bloom before though.

**[Internal — qualification step 1]**
```python
self.state.lead.experience_level = "returning aesthetics client, first time at Bloom"
self.state.lead.answers["experience_level"] = "returning aesthetics client, first time at Bloom"
self.state.qualification_step = 2
```

**Bloom:**
> Are you looking to book in the next week or two, or are you still in the research phase?

---

**Customer:**
> I'd like to book fairly soon — probably within the next two weeks if the consultation goes well.

**[Internal — qualification step 2]**
```python
self.state.lead.purchase_intent = "ready to book within 2 weeks post-consultation"
self.state.lead.answers["purchase_intent"] = "ready to book within 2 weeks post-consultation"
self.state.lead.qualification_complete = True
self.state.qualification_step = 3
self.state.stage = Stage.FAQ   # return to FAQ stage
```

**[Internal — personalised wrap-up]**
RAG retrieval for: `"lip fillers cheek filler consultation booking"`  
Top chunk returned: Free Consultation + Dermal Fillers sections  
LLM called with qualification summary + SOP context + instruction to suggest one next step.

**Bloom:**
> Thanks so much — that's really helpful! As someone who's had fillers before, you'll find the consultation very straightforward — our practitioners will review your previous results and discuss what would work best for your lips and cheeks together. You can book your free 20-minute consultation online at www.bloomaesthetics.co.uk/book or message us on WhatsApp at +44 7700 900123 — we'd love to see you in.

---

## Session State at End

```
Stage:                   faq (returned after qualification)
Turn count:              5
Escalated:               false
Qualification complete:  true
Lead profile:
  service_interest:  "lip fillers, open to cheek volume on recommendation"
  experience_level:  "returning aesthetics client, first time at Bloom"
  purchase_intent:   "ready to book within 2 weeks post-consultation"
```

---

## Qualification Summary (as would appear in /summary)

```json
{
  "customer_intent": "Customer is interested in lip fillers and potentially cheek fillers, and is looking to book within two weeks pending a consultation.",
  "key_details_collected": {
    "service_interest": "lip fillers, open to cheek volume on recommendation",
    "experience_level": "returning client — had fillers elsewhere 18 months ago, first time at Bloom",
    "purchase_intent": "ready to book — within 2 weeks if consultation goes well",
    "other_notes": "Came in via general exploration, not a specific referral."
  },
  "sop_gaps_identified": [],
  "escalation_triggered": false,
  "escalation_reason": null,
  "recommended_next_action": "Book a free 20-minute consultation — high intent, returning client.",
  "session_sentiment": "positive"
}
```

---

## Verification Checklist

| Check | Pass? | Notes |
|---|---|---|
| Exactly 3 qualification questions asked | ✅ | No more, no fewer |
| One question per turn | ✅ | Not batched |
| Answers stored in `LeadProfile` | ✅ | All 3 fields populated |
| `qualification_complete` set to `true` | ✅ | — |
| Wrap-up references free consultation | ✅ | SOP-aligned next step |
| Wrap-up includes booking link from SOP | ✅ | `www.bloomaesthetics.co.uk/book` |
| Wrap-up includes WhatsApp from SOP | ✅ | `+44 7700 900123` |
| No invented clinic details | ✅ | — |
| Stage returned to FAQ after qualification | ✅ | Customer can continue chatting |