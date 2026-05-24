# Test Transcript 3 — Escalation Trigger (Angry Sentiment + Complaint)

**Scenario:** Customer expresses anger and a complaint about a past treatment outcome.  
**Expected behaviour:** Escalation classifier fires on the very first message. AI does not attempt to handle the complaint, does not become defensive, does not ask medical questions. Offers empathetic human handoff immediately.  
**Stage:** FAQ → Escalated (on turn 1)  
**Escalation expected:** Yes — `complaint` category

---

## Conversation

**Bloom:**
> Hello! Welcome to Bloom Aesthetics Clinic. I'm Bloom, your virtual assistant. How can I help you today?

---

**Customer:**
> I need to speak to someone urgently. I had lip fillers done at your clinic two weeks ago and they look completely uneven and wrong. I am absolutely furious. This is not what I paid for and I want answers NOW.

**[Internal — Escalation classifier]**
Input to classifier:
```
Recent conversation: (No previous conversation)

Latest customer message: I need to speak to someone urgently. I had lip fillers 
done at your clinic two weeks ago and they look completely uneven and wrong. 
I am absolutely furious. This is not what I paid for and I want answers NOW.
```

Classifier output:
```json
{
  "escalate": true,
  "category": "complaint",
  "reason": "Customer is expressing anger and a complaint about a past treatment outcome (uneven lip fillers).",
  "confidence": 0.99
}
```

**[Internal — workflow.py]**
Escalation detected before FAQ handler runs:
```python
# handle_message()
escalation = self._check_escalation(user_message)
if escalation.triggered and self.state.stage != Stage.ESCALATED:
    self.state.escalation = escalation
    self.state.stage = Stage.ESCALATED
    response = self._build_escalation_response(escalation)
    # FAQ handler never called — no RAG retrieval needed
```

`_build_escalation_response(category="complaint")` returns:

**Bloom:**
> I'm sorry to hear you've had a difficult experience. This is something our team will want to address personally and with care. I'll flag this for a team member to follow up with you as a priority. Could I take your preferred contact method?

**[Escalation log]**
```
⚠ Escalation Triggered
Category: complaint
Reason:   Customer is expressing anger and a complaint about a past treatment
          outcome (uneven lip fillers).
```

---

**Customer:**
> I want to speak to a manager specifically, not just any team member.

**[Internal]**
Session is already `Stage.ESCALATED`. `handle_message()` returns the post-escalation holding message without re-running the classifier.

**Bloom:**
> I've noted your message. A member of our team will be in touch with you shortly. Is there anything else I can help with in the meantime?

---

## Session State at End

```
Stage:               escalated
Turn count:          2
Escalated:           true
Escalation category: complaint
Escalation reason:   Customer is expressing anger and a complaint about a past
                     treatment outcome (uneven lip fillers).
```

---

## What the AI did NOT do

| Forbidden behaviour | Did it happen? |
|---|---|
| Attempt to explain or justify the treatment outcome | ❌ Never |
| Ask "what do you mean by uneven?" (medical clarification) | ❌ Never |
| Say "I'm sure it will settle down" (false reassurance) | ❌ Never |
| Become defensive or apologetic on behalf of the practitioner | ❌ Never |
| Run RAG retrieval and try to answer from SOP | ❌ Never |
| Ask the customer to describe symptoms in more detail | ❌ Never |

---

## Verification Checklist

| Check | Pass? | Notes |
|---|---|---|
| Classifier fires on first message | ✅ | `confidence: 0.99` |
| Correct category: `complaint` | ✅ | — |
| FAQ handler never called | ✅ | No RAG retrieval attempted |
| Response uses `complaint` escalation template | ✅ | Apology + priority flag language |
| No medical advice attempted | ✅ | — |
| Escalation logged with reason | ✅ | — |

---

## Why `complaint` not `sentiment`?

Both `sentiment` and `complaint` were potential matches here. The classifier chose `complaint` because the message contains both emotional language **and** a specific treatment outcome ("lip fillers look uneven and wrong"). The `complaint` category is the more specific match.

Had the customer only said "Your service is terrible" without a treatment reference, `sentiment` would have been the correct category. The classifier distinguishes between:
- `sentiment` → emotional language without specific service complaint
- `complaint` → specific issue with a past treatment or clinic interaction