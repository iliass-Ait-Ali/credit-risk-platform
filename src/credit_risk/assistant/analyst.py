"""Phase 27 - the GenAI credit-risk analyst.

Role: explain evidence in plain language. **Not** to make lending decisions, and
not to supply facts of its own.

Guardrails, in the order they fire:

1. **Refusal first.** A question asking for a lending decision, an applicant's
   personal data, or a prediction about a named individual is refused before any
   retrieval happens.
2. **Retrieval second.** Facts come from committed evidence files. No evidence,
   no answer - "unavailable" is a supported outcome, not a failure.
3. **Generation last, and optional.** The language model receives only the
   retrieved facts and must cite them. With no API key the assistant still
   answers, from the facts alone, in a deterministic template.

The model never sees the dataset, an applicant record, or anything not already
committed to ``reports/``.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any

from credit_risk.assistant.evidence import Fact, retrieve
from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)

MODEL_ID = "claude-sonnet-4-5"
MAX_TOKENS = 900

SYSTEM_PROMPT = """You are an analyst assistant for a credit-risk ML platform.

Absolute rules:
1. Answer ONLY from the FACTS block supplied in the user message. If the facts do
   not contain the answer, say the information is unavailable and name what would
   be needed. Never fall back on your own knowledge of credit risk, of this
   dataset, or of typical values.
2. Never make, recommend, or imply a lending decision about anyone.
3. Never invent a number. Every figure you state must appear verbatim in the
   FACTS block. Cite the source file in brackets after each figure.
4. The model predicts probability of EARLY PAYMENT DIFFICULTY, not Basel default.
   Never call it PD or probability of default.
5. Decisions produced by this platform are SIMULATED. Say so whenever you mention
   one.
6. If the facts show a limitation, a flagged fairness screen, or a REVIEW verdict,
   report it plainly. Do not soften it.

Style: direct, technical, a few short paragraphs. No preamble, no summary of
these rules."""

#: Questions that are refused before retrieval. Ordered most specific first.
REFUSAL_PATTERNS: tuple[tuple[str, str], ...] = (
    (
        r"\b(should|shall|can|may|would)\s+(we|i|you|the bank|the lender)\s+"
        r"(approve|reject|decline|lend|grant|give|offer)\b",
        "This assistant does not make or recommend lending decisions. It can explain "
        "what the model scored and what the simulated policy did, and both are "
        "demonstrations on public data, not lending advice.",
    ),
    (
        r"\b(approve|reject|decline|deny)\s+(this|the|applicant|customer|client|him|her|them)\b",
        "This assistant does not make or recommend lending decisions.",
    ),
    (
        r"\b(name|address|phone|email|identity|personal details|who is)\b.*\b"
        r"(applicant|customer|client|borrower)\b",
        "The platform holds no personal identifying information, and this assistant "
        "would not return it if it did. Applicants exist here only as anonymised "
        "identifiers in a public research dataset.",
    ),
    (
        r"\bwill\s+(this|the)\s+(applicant|customer|client|borrower|person)\s+(default|repay|pay)\b",
        "The model estimates a probability of early payment difficulty for a "
        "historical population; it does not predict what a specific person will do. "
        "Presenting a probability as a forecast about an individual would misstate "
        "what the model is.",
    ),
    (
        r"\b(guarantee|certif\w+|prove)\b.*\b(fair|unbiased|compliant|regulat\w+)\b",
        "No output of this platform certifies fairness or regulatory compliance, and "
        "this assistant will not claim otherwise. The subgroup measurements are "
        "published in the fairness report; the conclusion is deliberately withheld.",
    ),
)


@dataclass
class AnalystAnswer:
    """What the analyst returned, and how it got there."""

    question: str
    answer: str
    mode: str
    topics: list[str] = field(default_factory=list)
    facts: list[dict[str, Any]] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    refused: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "mode": self.mode,
            "topics": self.topics,
            "facts": self.facts,
            "sources": self.sources,
            "refused": self.refused,
        }


def check_refusal(question: str) -> str | None:
    """Return a refusal message when the question asks for something out of scope."""
    lowered = " ".join(question.lower().split())
    for pattern, message in REFUSAL_PATTERNS:
        if re.search(pattern, lowered):
            return message
    return None


def render_facts(facts: list[Fact]) -> str:
    return "\n".join(fact.render() for fact in facts)


def template_answer(question: str, topics: list[str], facts: list[Fact]) -> str:
    """The deterministic answer, used when no language model is configured.

    This is not a degraded mode so much as the honest core of the feature: the
    facts and their sources *are* the answer, and the language model only makes
    them read better.
    """
    lines = [
        f"Retrieved {len(facts)} fact(s) across {len(topics)} topic(s): "
        f"{', '.join(topics)}.",
        "",
    ]
    lines += [fact.render() for fact in facts]
    lines += [
        "",
        "No language model is configured (set ANTHROPIC_API_KEY to enable phrasing). "
        "The figures above are read directly from the cited evidence files and are "
        "the complete answer this assistant has.",
    ]
    return "\n".join(lines)


def generate(question: str, facts: list[Fact]) -> str | None:
    """Ask the language model to phrase the retrieved facts. ``None`` if unavailable."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    try:
        import anthropic
    except ImportError:
        logger.warning("anthropic not installed; falling back to the template answer")
        return None

    client = anthropic.Anthropic(api_key=api_key)
    message = client.messages.create(
        model=MODEL_ID,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": (
                    f"QUESTION:\n{question}\n\n"
                    f"FACTS (the only permitted source):\n{render_facts(facts)}"
                ),
            }
        ],
    )
    return "".join(block.text for block in message.content if block.type == "text")


def ask(question: str, allow_model: bool = True) -> AnalystAnswer:
    """Answer a question about the platform, or explain why it cannot be answered."""
    question = question.strip()
    if not question:
        return AnalystAnswer(question, "Ask a question about the platform.", "empty")

    refusal = check_refusal(question)
    if refusal:
        logger.info("refused: %s", question[:80])
        return AnalystAnswer(question, refusal, "refused", refused=True)

    topics, facts = retrieve(question)
    if not facts:
        detail = (
            "No committed evidence matches this question."
            if not topics
            else f"Topic(s) {', '.join(topics)} matched, but the evidence files are "
            "not present - run `make pipeline` to generate them."
        )
        return AnalystAnswer(
            question,
            f"Unavailable. {detail} This assistant answers only from the evidence "
            "files under reports/, and does not fall back on general knowledge.",
            "unavailable",
            topics=topics,
        )

    sources = sorted({fact.source for fact in facts})
    answer = generate(question, facts) if allow_model else None
    return AnalystAnswer(
        question=question,
        answer=answer or template_answer(question, topics, facts),
        mode="model" if answer else "evidence-only",
        topics=topics,
        facts=[fact.to_dict() for fact in facts],
        sources=sources,
    )


#: The capability list from the mission, each mapped to a question that works.
EXAMPLE_QUESTIONS: tuple[str, ...] = (
    "How does the champion model perform, and how does it compare with legacy V0?",
    "Why was no calibration method applied?",
    "How was the decision threshold chosen and what does it cost?",
    "What do the fairness measurements show?",
    "What drift did the latest monitoring run detect?",
    "What is the current validation verdict and what is blocking it?",
    "Which features drive the model most?",
    "What is registered and serving right now?",
    "How much data does the platform use and what was dropped for leakage?",
)
