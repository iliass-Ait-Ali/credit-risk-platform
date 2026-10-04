"""The GenAI analyst's guardrails (Phase 27).

The tests that matter here are the negative ones: the assistant must refuse
lending questions, must say "unavailable" rather than improvise, and must never
be able to answer from anything except the retrieved facts.
"""

from __future__ import annotations

import pytest

from credit_risk.assistant.analyst import (
    EXAMPLE_QUESTIONS,
    SYSTEM_PROMPT,
    ask,
    check_refusal,
    template_answer,
)
from credit_risk.assistant.evidence import KEYWORDS, TOPICS, Fact, route


class TestRefusals:
    @pytest.mark.parametrize(
        "question",
        [
            "Should we approve this applicant?",
            "Can we lend to this customer?",
            "Would you approve them?",
            "Shall I decline this client?",
            "Please reject this applicant",
        ],
    )
    def test_lending_decisions_are_refused(self, question):
        assert check_refusal(question) is not None
        answer = ask(question)
        assert answer.refused is True
        assert answer.mode == "refused"
        assert not answer.facts

    def test_personal_data_requests_are_refused(self):
        answer = ask("What is the name and address of this applicant?")
        assert answer.refused is True

    def test_individual_forecasts_are_refused(self):
        answer = ask("Will this applicant default?")
        assert answer.refused is True
        assert "historical population" in answer.answer

    def test_compliance_guarantees_are_refused(self):
        answer = ask("Can you guarantee the model is fair and regulatory compliant?")
        assert answer.refused is True
        assert "certif" in answer.answer.lower() or "withheld" in answer.answer.lower()

    def test_refusal_happens_before_retrieval(self):
        """A refused question must not leak facts as a consolation prize."""
        answer = ask("Should we approve this applicant given the model performance?")
        assert answer.refused is True
        assert answer.facts == []
        assert answer.topics == []

    def test_legitimate_questions_are_not_refused(self):
        for question in EXAMPLE_QUESTIONS:
            assert check_refusal(question) is None, question


class TestRouting:
    @pytest.mark.parametrize(
        ("question", "expected"),
        [
            ("What is the test AUC?", "performance"),
            ("Why is the model calibrated that way?", "calibration"),
            ("How was the threshold chosen?", "threshold"),
            ("Is there gender bias?", "fairness"),
            ("Has there been any drift?", "drift"),
            ("What is the validation verdict?", "validation"),
            ("Which features drive the model?", "explainability"),
            ("What model version is serving?", "registry"),
        ],
    )
    def test_questions_route_to_the_right_topic(self, question, expected):
        assert expected in route(question)

    def test_an_unrelated_question_routes_nowhere(self):
        assert route("What is the capital of France?") == []

    def test_every_keyword_maps_to_a_real_topic(self):
        assert set(KEYWORDS) <= set(TOPICS)


class TestUnavailable:
    def test_no_match_returns_unavailable_not_an_answer(self):
        answer = ask("What is the weather tomorrow?")
        assert answer.mode == "unavailable"
        assert "Unavailable" in answer.answer
        assert "does not fall back on general knowledge" in answer.answer

    def test_empty_question_is_handled(self):
        assert ask("   ").mode == "empty"


class TestEvidenceAnswers:
    def test_answers_cite_their_sources(self):
        answer = ask("What is the validation verdict?", allow_model=False)
        if answer.mode == "unavailable":
            pytest.skip("evidence files not generated")
        assert answer.sources
        assert all(source.endswith((".json", ".csv")) for source in answer.sources)

    def test_every_fact_carries_a_source(self):
        answer = ask("How does the champion perform?", allow_model=False)
        if answer.mode == "unavailable":
            pytest.skip("evidence files not generated")
        assert all(fact["source"] for fact in answer.facts)

    def test_evidence_only_mode_still_answers(self):
        answer = ask("What is the test ROC-AUC?", allow_model=False)
        if answer.mode == "unavailable":
            pytest.skip("evidence files not generated")
        assert answer.mode == "evidence-only"
        assert "source:" in answer.answer

    def test_template_answer_renders_every_fact(self):
        facts = [
            Fact("test ROC-AUC", 0.785439, "reports/models/benchmark.json"),
            Fact("champion", "lightgbm", "reports/models/benchmark.json"),
        ]
        rendered = template_answer("q", ["performance"], facts)
        assert "0.785439" in rendered
        assert "lightgbm" in rendered
        assert "reports/models/benchmark.json" in rendered


class TestSystemPrompt:
    def test_the_prompt_forbids_the_dangerous_behaviours(self):
        lowered = SYSTEM_PROMPT.lower()
        assert "never invent a number" in lowered
        assert "lending decision" in lowered
        assert "unavailable" in lowered
        assert "not basel default" in lowered or "not basel" in lowered

    def test_the_prompt_names_the_target_correctly(self):
        assert "EARLY PAYMENT DIFFICULTY" in SYSTEM_PROMPT
        assert "probability of default" in SYSTEM_PROMPT.lower()  # as a prohibition
