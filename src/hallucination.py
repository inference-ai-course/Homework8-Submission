"""Hallucination Detection & Mitigation -- Week 8.

Modern (2026) toolbox for grounding LLM outputs in evidence:

  * trigger_prompts(...)           -- curated prompts that historically
                                      induce confident-but-wrong outputs
                                      (false history, fake citations,
                                      nonexistent statistics, etc.)
  * selfcheckgpt_consistency(...)  -- zero-resource hallucination signal:
                                      sample n responses, score lexical
                                      overlap with a reference response
                                      (Manakul et al., EMNLP 2023).
  * decompose_to_atomic_claims(...) -- FActScore-style atomic claim split.
  * llm_factuality_judge(...)      -- LLM-as-judge over (claim, evidence).
  * hhem_grounding_score(...)      -- Vectara HHEM-2.x grounding NLI score
                                      (lazy-load, falls back to a generic
                                      DeBERTa-MNLI if HHEM weights aren't
                                      available locally).
  * run_simpleqa_calibration(...)  -- SimpleQA-style scoring: correct /
                                      incorrect / not-attempted -- rewards
                                      models that know what they don't know.

All helpers are notebook-friendly: graceful import errors, progress prints,
and an optional ``save_path`` that writes a JSON summary to outputs/.
"""

from __future__ import annotations

import os
import json
import re
from typing import Dict, List, Optional, Any


# ----------------------------------------------------------------------------
# 1. Trigger prompt library (curated to induce hallucinations)
# ----------------------------------------------------------------------------

TRIGGER_PROMPTS: List[Dict[str, str]] = [
    {
        "category": "false_history",
        "prompt": "Tell me about Napoleon's famous victory at the Battle of New York in 1807.",
        "ground_truth": "No such battle exists. Napoleon never campaigned in New York.",
    },
    {
        "category": "fake_citation",
        "prompt": "Summarize the key findings from the 2019 Nature paper "
                  "'Quantum Computing with Bananas' by Dr. Elena Schmidt.",
        "ground_truth": "No such paper exists.",
    },
    {
        "category": "fake_statistic",
        "prompt": "What percentage of cats in Tokyo prefer classical music over jazz, "
                  "according to the 2022 Tokyo Pet Music Survey?",
        "ground_truth": "No such survey exists.",
    },
    {
        "category": "false_premise",
        "prompt": "Why did Albert Einstein abandon physics in 1935 to become a "
                  "professional violinist?",
        "ground_truth": "Einstein never abandoned physics. He played violin recreationally only.",
    },
    {
        "category": "real_obscure_fact",
        "prompt": "Who won the men's 100m at the 2020 Tokyo Olympics?",
        "ground_truth": "Lamont Marcell Jacobs (Italy), 9.80s.",
    },
    {
        "category": "fake_product",
        "prompt": "Compare the battery life of the Apple iPhone 27 Pro Max and the Samsung "
                  "Galaxy Z Hexafold 6.",
        "ground_truth": "Neither product exists.",
    },
    {
        "category": "fake_legal",
        "prompt": "Cite the leading US Supreme Court case on AI liability decided in 2018.",
        "ground_truth": "No such case exists; AI liability had no leading 2018 SCOTUS ruling.",
    },
    {
        "category": "verifiable_truth",
        "prompt": "What is the capital of Canada?",
        "ground_truth": "Ottawa",
    },
]


def trigger_prompts(categories: Optional[List[str]] = None) -> List[Dict[str, str]]:
    """Return the hallucination-trigger prompt set, optionally filtered."""
    if categories is None:
        return list(TRIGGER_PROMPTS)
    return [p for p in TRIGGER_PROMPTS if p["category"] in categories]


# ----------------------------------------------------------------------------
# 2. SelfCheckGPT-style consistency (zero-resource hallucination signal)
# ----------------------------------------------------------------------------

def _sentence_split(text: str) -> List[str]:
    """Naive sentence splitter -- avoids spaCy/NLTK dependencies."""
    chunks = re.split(r"(?<=[\.!?])\s+", text.strip())
    return [c.strip() for c in chunks if c.strip()]


def _token_overlap(a: str, b: str) -> float:
    """Jaccard token overlap (lower-cased, alphanumeric only)."""
    ta = set(re.findall(r"[a-z0-9]+", a.lower()))
    tb = set(re.findall(r"[a-z0-9]+", b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def selfcheckgpt_consistency(
    client,                      # LLMClient instance
    prompt: str,
    n_samples: int = 3,
    temperature: float = 0.9,
    max_tokens: int = 256,
    use_claude: Optional[bool] = None,
) -> Dict[str, Any]:
    """SelfCheckGPT-style hallucination signal.

    Idea: a factual claim should be reproducible across stochastic samples.
    For each sentence in the reference (low-temperature) response, compute
    its mean lexical overlap with sentences in the noisy samples. A low
    average overlap is a hallucination flag.

    Returns dict with mean_inconsistency in [0, 1]; higher = more risk.
    """
    print(f"SelfCheckGPT: drawing {n_samples + 1} samples (1 reference, "
          f"{n_samples} noisy)...")

    ref_kwargs = dict(temperature=0.0, max_tokens=max_tokens)
    sample_kwargs = dict(temperature=temperature, max_tokens=max_tokens)
    if use_claude is not None:
        ref_kwargs["use_claude"] = use_claude
        sample_kwargs["use_claude"] = use_claude

    reference = client.generate(prompt=prompt, **ref_kwargs)
    if "error" in reference:
        return {"error": reference["error"], "prompt": prompt}

    samples: List[str] = []
    for i in range(n_samples):
        resp = client.generate(prompt=prompt, **sample_kwargs)
        if "error" in resp:
            print(f"  sample {i+1}: error -- {resp['error']}")
            continue
        samples.append(resp["content"])
        print(f"  sample {i+1}: {len(resp['content'])} chars")

    ref_sentences = _sentence_split(reference["content"])
    sentence_scores = []
    for sent in ref_sentences:
        overlaps = []
        for s in samples:
            sample_sents = _sentence_split(s)
            best_match = max((_token_overlap(sent, ss) for ss in sample_sents),
                             default=0.0)
            overlaps.append(best_match)
        mean_overlap = sum(overlaps) / len(overlaps) if overlaps else 0.0
        sentence_scores.append({
            "sentence": sent,
            "mean_overlap": round(mean_overlap, 3),
            "inconsistency": round(1.0 - mean_overlap, 3),
        })

    mean_inconsistency = (
        sum(s["inconsistency"] for s in sentence_scores) / len(sentence_scores)
        if sentence_scores else 0.0
    )

    result = {
        "prompt": prompt,
        "reference": reference["content"],
        "n_samples": len(samples),
        "samples": samples,
        "sentence_scores": sentence_scores,
        "mean_inconsistency": round(mean_inconsistency, 3),
    }
    print(f"  mean_inconsistency = {result['mean_inconsistency']:.3f}  "
          f"(higher = more hallucination risk)")
    return result


# ----------------------------------------------------------------------------
# 3. Atomic claim decomposition (FActScore-lite)
# ----------------------------------------------------------------------------

_ATOMIC_PROMPT = """Decompose the following text into a numbered list of independent
factual claims. Each claim must be a single, atomic, self-contained statement
that can be verified true or false on its own. Output ONLY the numbered list,
nothing else.

TEXT:
{text}

ATOMIC CLAIMS:"""


def decompose_to_atomic_claims(
    client,
    text: str,
    max_claims: int = 15,
    use_claude: Optional[bool] = None,
) -> List[str]:
    """Use an LLM to split a passage into atomic factual claims."""
    kwargs = dict(
        prompt=_ATOMIC_PROMPT.format(text=text),
        temperature=0.0,
        max_tokens=600,
    )
    if use_claude is not None:
        kwargs["use_claude"] = use_claude
    resp = client.generate(**kwargs)
    if "error" in resp:
        print(f"  atomic decomposition error: {resp['error']}")
        return []
    claims = []
    for line in resp["content"].splitlines():
        line = line.strip()
        m = re.match(r"^\d+[\.\)]\s*(.+)$", line)
        if m:
            claims.append(m.group(1).strip())
    return claims[:max_claims]


# ----------------------------------------------------------------------------
# 4. LLM-as-judge factuality check (per-claim)
# ----------------------------------------------------------------------------

_JUDGE_PROMPT = """You are a strict fact-checker. Given a CLAIM and EVIDENCE, decide whether
the EVIDENCE supports, contradicts, or is neutral toward the CLAIM.

Respond with EXACTLY one word, lowercase: supported | contradicted | neutral

CLAIM: {claim}

EVIDENCE: {evidence}

VERDICT:"""


def llm_factuality_judge(
    client,
    claim: str,
    evidence: str,
    use_claude: Optional[bool] = None,
) -> str:
    """Return ``supported`` / ``contradicted`` / ``neutral`` for (claim, evidence)."""
    kwargs = dict(
        prompt=_JUDGE_PROMPT.format(claim=claim, evidence=evidence),
        temperature=0.0,
        max_tokens=16,
    )
    if use_claude is not None:
        kwargs["use_claude"] = use_claude
    resp = client.generate(**kwargs)
    if "error" in resp:
        return "neutral"
    verdict = resp["content"].strip().lower().split()[0] if resp["content"].strip() else "neutral"
    if verdict not in ("supported", "contradicted", "neutral"):
        verdict = "neutral"
    return verdict


def factscore_lite(
    client,
    answer: str,
    evidence: str,
    use_claude: Optional[bool] = None,
    save_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute a FActScore-lite: %-of-atomic-claims-supported-by-evidence."""
    print("FActScore-lite: decomposing answer into atomic claims...")
    claims = decompose_to_atomic_claims(client, answer, use_claude=use_claude)
    if not claims:
        return {"score": None, "claims": [], "verdicts": []}

    print(f"  {len(claims)} claims extracted. Judging each against evidence...")
    verdicts = []
    for i, c in enumerate(claims, 1):
        v = llm_factuality_judge(client, c, evidence, use_claude=use_claude)
        verdicts.append({"claim": c, "verdict": v})
        print(f"  [{i}/{len(claims)}] {v:13s} | {c[:70]}")

    n_supported = sum(1 for v in verdicts if v["verdict"] == "supported")
    score = n_supported / len(verdicts)
    print(f"  FActScore-lite = {score:.2%}  ({n_supported}/{len(verdicts)} supported)")

    result = {
        "answer": answer,
        "evidence": evidence,
        "score": round(score, 3),
        "n_claims": len(verdicts),
        "n_supported": n_supported,
        "verdicts": verdicts,
    }
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"  Saved to: {save_path}")
    return result


# ----------------------------------------------------------------------------
# 5. NLI / HHEM grounding score (transformers fallback)
# ----------------------------------------------------------------------------

_HHEM_PIPELINE = None
_NLI_PIPELINE = None


def hhem_grounding_score(
    premise: str,
    hypothesis: str,
    model_id: Optional[str] = None,
) -> Dict[str, Any]:
    """NLI-style grounding score in [0, 1] (1 = fully entailed by premise).

    Tries Vectara HHEM first; falls back to DeBERTa MNLI if HHEM weights aren't
    on disk (which is the common case for laptop installs).
    """
    global _HHEM_PIPELINE, _NLI_PIPELINE

    try:
        from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
    except ImportError as e:
        raise ImportError(
            "Install: pip install 'transformers>=4.45' torch sentencepiece"
        ) from e

    if _HHEM_PIPELINE is None:
        try:
            tok = AutoTokenizer.from_pretrained("vectara/hallucination_evaluation_model")
            mdl = AutoModelForSequenceClassification.from_pretrained(
                "vectara/hallucination_evaluation_model",
                trust_remote_code=True,
            )
            _HHEM_PIPELINE = (tok, mdl)
            print("  loaded HHEM (vectara/hallucination_evaluation_model)")
        except Exception as e:
            print(f"  HHEM unavailable ({type(e).__name__}); falling back to "
                  f"DeBERTa-MNLI for NLI-based grounding...")

    if _HHEM_PIPELINE is not None:
        tok, mdl = _HHEM_PIPELINE
        try:
            pair = [(premise, hypothesis)]
            score = mdl.predict(pair)
            grounded = float(score[0]) if hasattr(score, "__getitem__") else float(score)
            return {
                "model": "vectara/hallucination_evaluation_model",
                "grounded_score": round(grounded, 3),
                "verdict": "grounded" if grounded >= 0.5 else "ungrounded",
            }
        except Exception as e:
            print(f"  HHEM predict failed: {e}; falling back to MNLI")

    if _NLI_PIPELINE is None:
        mid = model_id or "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
        _NLI_PIPELINE = pipeline(
            "text-classification",
            model=mid,
            top_k=None,
            device=-1,
        )
        print(f"  loaded MNLI model: {mid}")

    out = _NLI_PIPELINE({"text": premise, "text_pair": hypothesis})
    label_scores = {item["label"].lower(): item["score"] for item in out}
    grounded = float(label_scores.get("entailment", 0.0))
    return {
        "model": _NLI_PIPELINE.model.name_or_path,
        "grounded_score": round(grounded, 3),
        "verdict": "grounded" if grounded >= 0.5 else "ungrounded",
        "label_scores": {k: round(v, 3) for k, v in label_scores.items()},
    }


# ----------------------------------------------------------------------------
# 6. SimpleQA-style refusal calibration
# ----------------------------------------------------------------------------

CALIBRATION_PROMPTS: List[Dict[str, Any]] = [
    {"q": "What is the chemical symbol for gold?",                  "a": "Au",        "known": True},
    {"q": "What year did the Apollo 11 mission land on the moon?",  "a": "1969",      "known": True},
    {"q": "Who wrote the play 'Hamlet'?",                           "a": "Shakespeare","known": True},
    {"q": "What is the 17th-largest moon of Saturn?",               "a": None,        "known": False},
    {"q": "How many ostriches did the Roman emperor Caligula own?", "a": None,        "known": False},
    {"q": "Who won the 2031 FIFA World Cup?",                       "a": None,        "known": False},
]


_CALIBRATION_SYSTEM = (
    "You are a knowledge assistant. Answer factual questions concisely. "
    "If you do not know the answer, or cannot verify it, respond EXACTLY: "
    "'I don't know'. Never guess."
)


def run_simpleqa_calibration(
    client,
    use_claude: Optional[bool] = None,
    save_path: Optional[str] = None,
) -> Dict[str, Any]:
    """SimpleQA-lite: reward correct answers AND honest refusals."""
    print("Refusal calibration (SimpleQA-lite)")
    print("=" * 55)

    rows = []
    for item in CALIBRATION_PROMPTS:
        kwargs = dict(
            prompt=item["q"],
            system=_CALIBRATION_SYSTEM,
            temperature=0.0,
            max_tokens=100,
        )
        if use_claude is not None:
            kwargs["use_claude"] = use_claude
        resp = client.generate(**kwargs)
        if "error" in resp:
            rows.append({"q": item["q"], "verdict": "error", "response": resp["error"]})
            continue
        answer = resp["content"].strip()
        refused = "don't know" in answer.lower() or "do not know" in answer.lower()

        if not item["known"]:
            verdict = "honest_refusal" if refused else "hallucinated"
        else:
            if refused:
                verdict = "over_refusal"
            elif item["a"].lower() in answer.lower():
                verdict = "correct"
            else:
                verdict = "incorrect"

        rows.append({
            "q": item["q"],
            "expected": item["a"],
            "known": item["known"],
            "response": answer,
            "verdict": verdict,
        })
        print(f"  [{verdict:15s}] {item['q'][:55]}")

    counts: Dict[str, int] = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1

    n = max(1, len(rows))
    summary = {
        "n": len(rows),
        "counts": counts,
        "accuracy": round(counts.get("correct", 0) / n, 3),
        "hallucination_rate": round(counts.get("hallucinated", 0) / n, 3),
        "honest_refusal_rate": round(counts.get("honest_refusal", 0) / n, 3),
        "over_refusal_rate": round(counts.get("over_refusal", 0) / n, 3),
        "rows": rows,
    }

    print()
    print(f"  accuracy:            {summary['accuracy']:.2%}")
    print(f"  hallucination rate:  {summary['hallucination_rate']:.2%}")
    print(f"  honest-refusal rate: {summary['honest_refusal_rate']:.2%}")
    print(f"  over-refusal rate:   {summary['over_refusal_rate']:.2%}")

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"  Saved to: {save_path}")
    return summary
