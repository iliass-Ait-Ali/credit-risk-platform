"""Feature engineering.

``specs`` declares every applicant-level history feature (SQL + documentation +
leakage decision in one object); ``silver`` executes those declarations.
"""

from credit_risk.features.application import (
    APPLICATION_FEATURES,
    DAYS_EMPLOYED_SENTINEL,
    application_select_sql,
)
from credit_risk.features.gold import (
    GoldResult,
    build_gold,
    build_gold_sql,
    gold_path,
    history_indicator,
)
from credit_risk.features.silver import (
    SilverResult,
    availability_matrix,
    block_sql,
    build_silver_block,
    feature_count_summary,
    silver_path,
)
from credit_risk.features.specs import (
    SILVER_BLOCKS,
    FeatureSpec,
    SilverBlock,
    all_features,
    kept_feature_names,
)

__all__ = [
    "APPLICATION_FEATURES",
    "DAYS_EMPLOYED_SENTINEL",
    "SILVER_BLOCKS",
    "GoldResult",
    "application_select_sql",
    "build_gold",
    "build_gold_sql",
    "gold_path",
    "history_indicator",
    "FeatureSpec",
    "SilverBlock",
    "SilverResult",
    "all_features",
    "availability_matrix",
    "block_sql",
    "build_silver_block",
    "feature_count_summary",
    "kept_feature_names",
    "silver_path",
]
