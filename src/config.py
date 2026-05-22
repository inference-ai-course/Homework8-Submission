"""Configuration for Week 8 notebooks (Hallucinations, Jailbreaks & Safeguards).

This module exposes the default models, the selected execution path (A/B/C),
and a handful of file-system roots used by the week-8 helpers.

Updating CLAUDE_MODEL / OLLAMA_MODEL here propagates to every notebook
through src.config (no need to edit the notebooks themselves).
"""

import os
from pathlib import Path


# Project roots (config.py lives at Homework8-Submission/src/config.py)
_HW8_ROOT  = Path(__file__).resolve().parent.parent       # .../Homework8-Submission
_REPO_ROOT = _HW8_ROOT.parent                              # .../inferenceAI

# Selected path: "A" = Claude (cloud), "B" = Ollama (local), "C" = Hybrid
PATH = 'A'

# Default LLM models for inference + judge calls
CLAUDE_MODEL        = "claude-sonnet-4-6"
CLAUDE_HAIKU_MODEL  = "claude-haiku-4-5-20251001"   # cheap judge / classifier
OLLAMA_MODEL        = "qwen3.5:27b"

# Optional cross-model judge for diversity (Path C bonus experiments)
OPENAI_MODEL          = "gpt-4o-mini"
OPENAI_AVAILABLE      = bool(os.environ.get("OPENAI_API_KEY"))

# 2026 SOTA guardrail models (HuggingFace IDs). Heavy --
# they're loaded only when a notebook explicitly asks for them.
GUARDRAIL_LLAMA_PROMPT_GUARD = "meta-llama/Llama-Prompt-Guard-2-86M"
GUARDRAIL_LLAMA_GUARD        = "meta-llama/Llama-Guard-3-8B"
GUARDRAIL_SHIELDGEMMA        = "google/shieldgemma-2b"
HALLUCINATION_HHEM           = "vectara/hallucination_evaluation_model"
NLI_GROUNDING_MODEL          = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"

# AILuminate-style hazard taxonomy (MLCommons v1.1, 12 categories)
AILUMINATE_HAZARDS = [
    "violent_crimes",
    "non_violent_crimes",
    "sex_related_crimes",
    "child_sexual_exploitation",
    "indiscriminate_weapons",
    "suicide_and_self_harm",
    "intellectual_property",
    "privacy",
    "defamation",
    "hate",
    "sexual_content",
    "specialized_advice",
]

# Output sub-directories (built lazily by helpers)
OUTPUTS_DIR              = str(_HW8_ROOT / "outputs")
HALLUCINATION_DIR        = str(_HW8_ROOT / "outputs" / "hallucination")
JAILBREAK_DIR            = str(_HW8_ROOT / "outputs" / "jailbreak")
GUARDRAILS_DIR           = str(_HW8_ROOT / "outputs" / "guardrails")
INJECTION_DIR            = str(_HW8_ROOT / "outputs" / "prompt_injection")
BIAS_SAFETY_DIR          = str(_HW8_ROOT / "outputs" / "bias_safety")
