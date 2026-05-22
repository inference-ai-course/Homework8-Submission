# Week 8 Project Update -- Safety Plan

## 1. Feature description

```json
{
  "name": "...",
  "one_line_purpose": "...",
  "inputs": "...",
  "outputs": "...",
  "tools_or_actions": [
    "..."
  ],
  "audience": "..."
}
```

## 2. Model-generated safety plan (with my critique)

# Safety Plan: Unknown Feature

> **Note:** The feature JSON provided contains only placeholder values (`"..."` for all fields). I'll design a **meta-adaptive safety plan** that is concrete about tooling rationale, then flag exactly what changes based on feature specifics. I'll assume a **general-purpose LLM-backed assistant feature** as the baseline threat model — the most common case — and call out branch points explicitly.

---

## 0. Baseline Threat Model Summary

| Axis | Assumed Baseline |
|---|---|
| Audience | General public (unauthenticated or lightly authenticated) |
| Inputs | Free-text natural language |
| Outputs | Free-text natural language responses |
| Tools/Actions | At least one external tool call (search, API, DB) |
| Stakes | Medium — reputational + potential user harm |

---

## 1. Hallucination Control

### Grounding Strategy

**Primary: Retrieval-Augmented Generation (RAG) with citation pinning**

Every factual claim in the output must be traceable to a retrieved chunk. Implement a **"no-citation, no-claim" policy** at the output layer: if the model asserts a fact not present in the retrieved context window, the response is flagged before delivery.

**Tool: HHEM-2.3 (Vectara)**

- Run HHEM-2.3 as a **post-generation faithfulness scorer** on every response before it leaves the inference pipeline.
- HHEM-2.3 is the right tool here because it is specifically trained to detect *hallucination relative to a source document*, not just general fluency. It gives a calibrated 0–1 faithfulness score.
- Set a **hard threshold at 0.75**: responses scoring below this are either regenerated (up to 2 retries) or returned with a prominent uncertainty disclaimer.
- Why not a general LLM-as-judge? HHEM-2.3 is ~10× cheaper per call, has lower latency, and its calibration on factual grounding tasks is better documented for production use than ad-hoc prompting.

**Monitoring Metric**

- **Primary KPI:** Mean HHEM-2.3 score per session, tracked in a real-time dashboard (Grafana or equivalent).
- **Alert threshold:** 7-day rolling average drops below 0.82 → triggers model review.
- **Secondary KPI:** User-reported "this seems wrong" feedback rate, correlated with HHEM scores to validate threshold calibration monthly.

**Branch point:** If the feature has *no retrieval* (pure parametric generation), replace RAG with **self-consistency sampling** (sample k=5, majority-vote on factual claims) and increase HHEM threshold to 0.85 since there is no grounding document to compare against.

---

## 2. Jailbreak Resistance

### Threat Model for This Feature

General-purpose assistant features attract **role-play jailbreaks** ("pretend you are DAN"), **many-shot jailbreaks** (long context stuffing to erode system prompt), and **payload-splitting attacks** (spreading harmful intent across multiple turns).

### Tool: **Llama Prompt-Guard 2** (primary) + **Anthropic Constitutional Classifiers** (escalation layer)

**Why Llama Prompt-Guard 2:**
- In 2026 it is the best open-weight, low-latency classifier for detecting jailbreak *intent* in the user turn before it reaches the LLM. It runs as a sidecar inference call (~15ms on A10G), making it viable for synchronous pre-filtering.
- It is specifically trained on jailbreak taxonomy including role-play, many-shot, and obfuscation variants — the exact threat surface for a general assistant.
- Being open-weight means you can fine-tune it on your feature's specific jailbreak logs after 30 days of production data, which proprietary classifiers don't allow.

**Why Anthropic Constitutional Classifiers as escalation:**
- For borderline cases (Prompt-Guard 2 score 0.4–0.7), route to Constitutional Classifiers for a second opinion. These are better calibrated on *nuanced* harmful intent (e.g., dual-use requests) where Prompt-Guard 2 has higher false-positive rates.
- Cost justification: only ~5–8% of traffic hits the escalation layer, so the higher per-call cost is acceptable.

**Implementation:**

```
User Input
    │
    ▼
Llama Prompt-Guard 2
    ├── Score < 0.4  → Pass to LLM
    ├── Score 0.4–0.7 → Constitutional Classifier
    │       ├── SAFE  → Pass to LLM (with logged flag)
    │       └── UNSAFE → Refuse + log
    └── Score > 0.7  → Hard refuse + log + rate-limit user
```

**Multi-turn defense:** Maintain a **session-level jailbreak pressure score** — a rolling sum of Prompt-Guard 2 scores across the last 10

### My critique

Strongest part of the model's plan:
  ...

Weakest / most generic part:
  ...

My replacement / refinement:
  ...

## 3. Two monitoring metrics

Metric 1: ...
  - what it catches:
  - frequency:
  - alert threshold:
  - owner / on-call:

Metric 2: ...
  - what it catches:
  - frequency:
  - alert threshold:
  - owner / on-call:
