"""The independent validation layer is conservative by construction."""

from __future__ import annotations

import json

import pytest
from credit_risk.config.paths import Paths
from credit_risk.governance import validation as v


def model_payload(auc=0.78, gap=0.02):
    return {
        "selection": {"champion": "lgbm"},
        "models": [
            {"name": "other", "reports": {"test": {"roc_auc": 0.5}}, "overfitting_gap": 0.0},
            {"name": "lgbm", "reports": {"test": {"roc_auc": auc}}, "overfitting_gap": gap},
        ],
    }


class TestChecks:
    def test_baseline(self):
        ok = {"status": "PASS", "champion": {"reports": {"test": {"roc_auc": 0.77}}}}
        assert v.check_baseline(ok)[0] == "PASS"
        assert v.check_baseline({**ok, "status": "FAIL"})[0] == "FAIL"

    def test_data_integrity_and_contracts(self):
        assert v.check_data_integrity({"tables": {"a": 1}})[0] == "PASS"
        assert v.check_data_integrity({"key_failures": ["x"]})[0] == "FAIL"
        assert v.check_contracts({"totals": {"PASS": 3, "FAIL": 0}})[0] == "PASS"
        assert v.check_contracts({"totals": {"PASS": 3, "FAIL": 2}})[0] == "FAIL"
        assert v.check_contracts({})[0] == "FAIL"  # absence of evidence is not a pass

    def test_leakage_requires_something_to_have_been_rejected(self):
        assert v.check_leakage({})[0] == "FAIL"
        assert v.check_leakage({"availability_summary": {"declared": 5, "dropped": 0}})[0] == "REVIEW"
        assert v.check_leakage({"availability_summary": {"declared": 5, "dropped": 1}})[0] == "PASS"

    def test_split(self):
        good = {"status": "PASS", "summary": {"event_rates": {"train": 0.08, "test": 0.081}}}
        assert v.check_split(good)[0] == "PASS"
        assert v.check_split({"status": "FAIL"})[0] == "FAIL"

    def test_discrimination_thresholds(self):
        assert v.check_discrimination(model_payload())[0] == "PASS"
        assert v.check_discrimination(model_payload(gap=0.08))[0] == "REVIEW"
        assert v.check_discrimination(model_payload(auc=0.6))[0] == "FAIL"

    def test_calibration(self):
        def payload(bias):
            return {
                "selection": {"method": "identity"},
                "test": {"identity": {"calibration_bias": bias, "expected_calibration_error": 0.004}},
            }

        assert v.check_calibration(payload(-0.0003))[0] == "PASS"
        assert v.check_calibration(payload(0.05))[0] == "FAIL"

    def test_threshold_default_is_not_a_pass(self):
        assert v.check_threshold({"optimal": {"threshold": 0.5}})[0] == "REVIEW"
        optimal = {"threshold": 0.083, "cost_saving_share": 0.33}
        assert v.check_threshold({"optimal": optimal})[0] == "PASS"

    def test_explainability_never_reaches_pass(self):
        assert v.check_explainability({"deterministic_reason_codes": False})[0] == "FAIL"
        low = {"deterministic_reason_codes": True, "template_coverage": {"coverage": 0.1}}
        high = {"deterministic_reason_codes": True, "template_coverage": {"coverage": 0.9}}
        assert v.check_explainability(low)[0] == "REVIEW"
        assert v.check_explainability(high)[0] == "REVIEW"

    def test_fairness_never_reaches_pass(self):
        assert v.check_fairness({})[0] == "NOT ASSESSED"
        clean = {"disparities": [{"attribute": "a", "passes_four_fifths_screen": True}]}
        verdict, detail = v.check_fairness(clean)
        assert verdict == "REVIEW" and "no compliance conclusion" in detail

    def test_tuning(self):
        assert v.check_tuning({"improvement": 0.01})[0] == "REVIEW"
        side = {"validation_roc_auc": 0.78, "overfitting_gap": 0.07}
        tuned = {"validation_roc_auc": 0.779, "overfitting_gap": 0.05}
        payload = {
            "improvement": 0.006,
            "n_completed": 25,
            "confirmation": {"baseline": side, "tuned": tuned},
        }
        assert v.check_tuning(payload)[0] == "PASS"

    def test_registry_requires_exactly_one_champion(self):
        def state(stages):
            return {
                "state": {
                    "champion": {"name": "m", "version": "1"},
                    "versions": [{"stage": stage} for stage in stages],
                }
            }

        assert v.check_registry({})[0] == "FAIL"
        assert v.check_registry(state(["champion", "retired"]))[0] == "PASS"
        assert v.check_registry(state(["champion", "champion"]))[0] == "FAIL"
        assert v.check_registry(state(["retired"]))[0] == "FAIL"

    def test_audit_trail(self):
        assert v.check_audit_trail({"predictions": 0})[0] == "NOT ASSESSED"
        assert v.check_audit_trail({"predictions": 2, "reviews": 1})[0] == "PASS"

    def test_inference_contract(self):
        assert v.check_inference_contract({"status": "PASS"})[0] == "PASS"
        assert v.check_inference_contract({"status": "FAIL"})[0] == "FAIL"


class TestDimension:
    @pytest.fixture
    def root(self, tmp_path, monkeypatch):
        monkeypatch.setattr(v, "PATHS", Paths(tmp_path))
        return tmp_path

    def test_missing_evidence_is_not_assessed(self, root):
        result = v.Dimension("d", "reports/x.json", lambda p: ("PASS", "")).evaluate()
        assert result["verdict"] == "NOT ASSESSED"

    def test_unavailable_capability_is_never_computed(self, root):
        dimension = v.Dimension("t", "-", lambda p: ("PASS", ""), unavailable_reason="no calendar")
        assert dimension.evaluate()["verdict"] == "NOT AVAILABLE"

    def test_unreadable_evidence_is_a_fail_not_a_pass(self, root):
        (root / "reports").mkdir()
        (root / "reports" / "x.json").write_text("{not json", encoding="utf-8")
        result = v.Dimension("d", "reports/x.json", lambda p: ("PASS", "")).evaluate()
        assert result["verdict"] == "FAIL" and "unreadable" in result["detail"]

    def test_check_is_applied_to_the_evidence(self, root):
        v.write_evidence(root / "reports" / "x.json", {"n": 3})
        dimension = v.Dimension("d", "reports/x.json", lambda p: ("PASS", f"n={p['n']}"))
        assert dimension.evaluate() == {
            "dimension": "d",
            "verdict": "PASS",
            "evidence": "reports/x.json",
            "detail": "n=3",
        }


class TestRunValidation:
    def run(self, monkeypatch, verdicts):
        dims = tuple(
            v.Dimension(f"d{i}", "-", lambda p: ("PASS", ""), unavailable_reason=None)
            for i in range(len(verdicts))
        )
        results = iter(verdicts)
        monkeypatch.setattr(
            v.Dimension,
            "evaluate",
            lambda self: {"dimension": self.name, "verdict": next(results)},
        )
        monkeypatch.setattr(v, "DIMENSIONS", dims)
        return v.run_validation()

    def test_a_failure_blocks_approval(self, monkeypatch):
        out = self.run(monkeypatch, ["PASS", "FAIL"])
        assert out["global_status"].startswith("NOT APPROVED")
        assert out["blocking_dimensions"] == ["d1"]

    def test_review_is_demo_only_and_blocking(self, monkeypatch):
        out = self.run(monkeypatch, ["PASS", "REVIEW", "SIMULATED"])
        assert out["global_status"] == "APPROVED FOR DEMONSTRATION ONLY"
        assert out["worst_severity"] == v.SEVERITY["REVIEW"]
        assert out["never_approved_for"] == "real credit decisions"

    def test_counts_cover_every_verdict(self, monkeypatch):
        out = self.run(monkeypatch, ["PASS", "PASS"])
        assert out["counts"]["PASS"] == 2 and set(out["counts"]) == set(v.SEVERITY)

    def test_the_real_dimension_list_is_complete_and_json_safe(self):
        assert len(v.DIMENSIONS) == 16
        json.dumps(v.run_validation(), default=str)
