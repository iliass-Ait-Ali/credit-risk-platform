"""Configuration invariants: the experimental protocol must stay well-formed."""

from __future__ import annotations

import pytest

from credit_risk.config.paths import PATHS
from credit_risk.config.settings import SplitConfig, load_experiment_config


def test_repository_root_is_detected():
    assert (PATHS.root / "configs" / "experiment.yaml").exists()
    assert PATHS.raw.name == "home-credit-default-risk"


def test_experiment_config_loads():
    config = load_experiment_config()
    assert config.random_seed == 42
    assert config.target == "TARGET"
    assert config.id_column == "SK_ID_CURR"
    assert config.primary_metric == "roc_auc"
    assert "brier" in config.secondary_metrics


def test_split_fractions_sum_to_one():
    config = load_experiment_config()
    total = config.split.train + config.split.validation + config.split.test
    assert total == pytest.approx(1.0)


def test_malformed_split_is_rejected():
    with pytest.raises(ValueError, match="sum to 1.0"):
        SplitConfig(train=0.7, validation=0.2, test=0.2)


def test_baseline_config_declares_a_tolerance():
    import yaml

    baseline = yaml.safe_load((PATHS.configs / "baseline.yaml").read_text(encoding="utf-8"))
    assert baseline["tolerance"] > 0
    assert baseline["decision_threshold"] == 0.5
    assert baseline["expected_shapes"]["n_features"] == 153
