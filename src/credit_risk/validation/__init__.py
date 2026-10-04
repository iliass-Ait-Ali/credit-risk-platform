"""Data contracts and their runner (Phase 3)."""

from credit_risk.validation.contracts import (
    CONTRACTS,
    GOLD_CONTRACT,
    SCORING_CONTRACT,
    ColumnContract,
    TableContract,
)
from credit_risk.validation.runner import (
    CheckResult,
    failures,
    run_contract,
    summarise,
    table_columns,
)

__all__ = [
    "CONTRACTS",
    "GOLD_CONTRACT",
    "SCORING_CONTRACT",
    "CheckResult",
    "ColumnContract",
    "TableContract",
    "failures",
    "run_contract",
    "summarise",
    "table_columns",
]
