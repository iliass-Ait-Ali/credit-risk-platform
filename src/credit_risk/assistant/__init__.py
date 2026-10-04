"""GenAI credit-risk analyst (Phase 27). Explains evidence; decides nothing."""

from credit_risk.assistant.analyst import (
    EXAMPLE_QUESTIONS,
    MODEL_ID,
    SYSTEM_PROMPT,
    AnalystAnswer,
    ask,
    check_refusal,
)
from credit_risk.assistant.evidence import KEYWORDS, TOPICS, Fact, retrieve, route

__all__ = [
    "EXAMPLE_QUESTIONS",
    "KEYWORDS",
    "MODEL_ID",
    "SYSTEM_PROMPT",
    "TOPICS",
    "AnalystAnswer",
    "Fact",
    "ask",
    "check_refusal",
    "retrieve",
    "route",
]
