"""The champion/challenger field is declared once and instantiable."""

from __future__ import annotations

import pytest
from credit_risk.models.candidates import CANDIDATES, Candidate, candidate


def test_names_are_unique():
    names = [entry.name for entry in CANDIDATES]
    assert len(names) == len(set(names)) == 7


@pytest.mark.parametrize("entry", CANDIDATES, ids=lambda entry: entry.name)
def test_every_candidate_builds_with_a_seed(entry):
    assert hasattr(entry.build(seed=7), "fit")


def test_no_candidate_uses_class_weighting():
    """ADR-018: balanced class weights made V0 scores uninterpretable."""
    for entry in CANDIDATES:
        assert "class_weight" not in entry.params
        assert "scale_pos_weight" not in entry.params


def test_every_candidate_states_its_rationale():
    assert all(len(entry.rationale) > 20 for entry in CANDIDATES)


def test_lookup_and_unknown_name():
    assert candidate("lightgbm").family == "lightgbm"
    with pytest.raises(KeyError, match="unknown candidate"):
        candidate("nope")


def test_unknown_family_is_rejected():
    with pytest.raises(ValueError, match="unknown model family"):
        Candidate("x", "bogus", "tree", "why").build(1)
