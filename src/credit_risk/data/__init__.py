"""Data access.

``legacy`` reads the frozen V0 artefacts read-only; ``bronze`` builds and queries
the Parquet copy of the raw Kaggle tables; ``raw_tables`` declares their grain.
"""

from credit_risk.data.bronze import (
    BronzeResult,
    bronze_path,
    bronze_relation,
    build_bronze_table,
    connect,
    referential_integrity,
    sentinel_counts,
)
from credit_risk.data.legacy import (
    LEGACY_SPLIT_FILES,
    LegacySplits,
    load_legacy_model,
    load_legacy_splits,
    raw_table_profile,
)
from credit_risk.data.raw_tables import (
    APPLICANT_KEY,
    HISTORY_TABLES,
    RAW_TABLES,
    SENTINELS,
    RawTableSpec,
)

__all__ = [
    "APPLICANT_KEY",
    "HISTORY_TABLES",
    "LEGACY_SPLIT_FILES",
    "RAW_TABLES",
    "SENTINELS",
    "BronzeResult",
    "LegacySplits",
    "RawTableSpec",
    "bronze_path",
    "bronze_relation",
    "build_bronze_table",
    "connect",
    "load_legacy_model",
    "load_legacy_splits",
    "raw_table_profile",
    "referential_integrity",
    "sentinel_counts",
]
