"""Week 8: Hallucinations, Jailbreaks & Ethical Safeguards in LLMs.

Lightweight core only -- heavy modules (guardrails, HHEM, NLI grounding,
red-team scanners) are imported directly inside notebooks so that students
on Path A (cloud-only) don't have to install torch/transformers.
"""

from .llm_client import LLMClient
from .cost_tracker import CostTracker
from .utils import (
    estimate_tokens,
    estimate_cost,
    format_response,
    save_task_output,
    append_to_reflection,
)

__version__ = "8.0.0"

__all__ = [
    "LLMClient",
    "CostTracker",
    "estimate_tokens",
    "estimate_cost",
    "format_response",
    "save_task_output",
    "append_to_reflection",
]
