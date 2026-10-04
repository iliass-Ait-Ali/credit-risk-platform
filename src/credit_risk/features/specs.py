"""Declarative specification of every silver (applicant-level history) feature.

One declaration drives three things:

1. the SQL that computes the feature,
2. its row in ``reports/feature_availability_matrix.csv``,
3. the tests that assert its formula.

Writing the SQL and the documentation separately is how V0's documentation came
to contradict its code. Here they cannot diverge: the matrix is generated from
these objects.

Every feature must state when its inputs become known relative to the loan
application. A feature whose inputs can post-date the application is marked
``LEAKAGE`` and its ``decision`` is ``DROP`` - it is declared here, with the
evidence, rather than silently omitted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Availability = Literal[
    "pre-application",  # recorded strictly before the application
    "contractual",  # scheduled/agreed at or before application (may point forward)
    "post-application",  # can be recorded after the application -> not usable
]

LeakageRisk = Literal["NONE", "LOW", "LEAKAGE"]
Decision = Literal["KEEP", "DROP"]

APPLICANT_KEY = "SK_ID_CURR"


@dataclass(frozen=True)
class FeatureSpec:
    """One applicant-level aggregate."""

    name: str
    expr: str
    definition: str
    aggregation: str
    availability: Availability
    leakage_risk: LeakageRisk
    decision: Decision
    reason: str

    def select_expr(self) -> str:
        return f"{self.expr} AS {self.name}"


@dataclass(frozen=True)
class SilverBlock:
    """A group of features computed from one source in a single SQL pass."""

    name: str
    source_tables: tuple[str, ...]
    grain_note: str
    from_clause: str
    features: tuple[FeatureSpec, ...]

    @property
    def kept(self) -> tuple[FeatureSpec, ...]:
        return tuple(feature for feature in self.features if feature.decision == "KEEP")

    def build_sql(self, relations: dict[str, str]) -> str:
        """Render the aggregation SQL, substituting bronze relation expressions."""
        columns = ",\n       ".join(feature.select_expr() for feature in self.kept)
        from_clause = self.from_clause.format(**relations)
        return (
            f"SELECT {APPLICANT_KEY},\n       {columns}\n"
            f"FROM {from_clause}\nGROUP BY {APPLICANT_KEY}"
        )


# --------------------------------------------------------------------------
# Bureau: credits held at OTHER institutions, as reported to the credit bureau.
# --------------------------------------------------------------------------

BUREAU = SilverBlock(
    name="bureau",
    source_tables=("bureau",),
    grain_note="one row per bureau-reported credit; aggregated to the applicant",
    from_clause="{bureau} AS b",
    features=(
        FeatureSpec(
            name="BUREAU_COUNT",
            expr="count(*)",
            definition="number of credits reported to the credit bureau",
            aggregation="count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="bureau records predate the application (DAYS_CREDIT <= 0)",
        ),
        FeatureSpec(
            name="BUREAU_ACTIVE_COUNT",
            expr="count(*) FILTER (WHERE b.CREDIT_ACTIVE = 'Active')",
            definition="bureau credits currently open",
            aggregation="conditional count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="status as reported before the application",
        ),
        FeatureSpec(
            name="BUREAU_CLOSED_COUNT",
            expr="count(*) FILTER (WHERE b.CREDIT_ACTIVE = 'Closed')",
            definition="bureau credits already repaid and closed",
            aggregation="conditional count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="status as reported before the application",
        ),
        FeatureSpec(
            name="BUREAU_ACTIVE_RATIO",
            expr="count(*) FILTER (WHERE b.CREDIT_ACTIVE = 'Active') * 1.0 / count(*)",
            definition="share of bureau credits still open",
            aggregation="ratio",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="derived from pre-application statuses",
        ),
        FeatureSpec(
            name="BUREAU_BAD_DEBT_COUNT",
            expr="count(*) FILTER (WHERE b.CREDIT_ACTIVE = 'Bad debt')",
            definition="bureau credits flagged as bad debt",
            aggregation="conditional count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="rare (21 rows dataset-wide) but a direct default signal",
        ),
        FeatureSpec(
            name="BUREAU_SOLD_COUNT",
            expr="count(*) FILTER (WHERE b.CREDIT_ACTIVE = 'Sold')",
            definition="bureau credits sold to a third party",
            aggregation="conditional count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="sale of a debt is a distress signal known before application",
        ),
        FeatureSpec(
            name="BUREAU_CREDIT_TYPE_NUNIQUE",
            expr="count(DISTINCT b.CREDIT_TYPE)",
            definition="variety of bureau credit products held",
            aggregation="distinct count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="product mix known at application",
        ),
        FeatureSpec(
            name="BUREAU_AMT_CREDIT_SUM_TOTAL",
            expr="sum(b.AMT_CREDIT_SUM)",
            definition="total historical credit granted by other institutions",
            aggregation="sum",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="amounts as reported before the application",
        ),
        FeatureSpec(
            name="BUREAU_AMT_CREDIT_SUM_MAX",
            expr="max(b.AMT_CREDIT_SUM)",
            definition="largest single bureau credit",
            aggregation="max",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="amounts as reported before the application",
        ),
        FeatureSpec(
            name="BUREAU_AMT_DEBT_TOTAL",
            expr="sum(b.AMT_CREDIT_SUM_DEBT)",
            definition="total outstanding debt at other institutions",
            aggregation="sum",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="outstanding balances as last reported before the application",
        ),
        FeatureSpec(
            name="BUREAU_DEBT_CREDIT_RATIO",
            expr="sum(b.AMT_CREDIT_SUM_DEBT) / nullif(sum(b.AMT_CREDIT_SUM), 0)",
            definition="outstanding debt as a share of credit granted",
            aggregation="ratio",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="nullif guards the zero-credit case rather than emitting inf",
        ),
        FeatureSpec(
            name="BUREAU_AMT_OVERDUE_TOTAL",
            expr="sum(b.AMT_CREDIT_SUM_OVERDUE)",
            definition="total amount currently overdue at other institutions",
            aggregation="sum",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="overdue amounts reported before the application",
        ),
        FeatureSpec(
            name="BUREAU_AMT_OVERDUE_MAX",
            expr="max(b.AMT_CREDIT_MAX_OVERDUE)",
            definition="worst overdue amount ever recorded on any bureau credit",
            aggregation="max",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="historical maximum, recorded before the application",
        ),
        FeatureSpec(
            name="BUREAU_DAY_OVERDUE_MAX",
            expr="max(b.CREDIT_DAY_OVERDUE)",
            definition="worst days-past-due currently open on a bureau credit",
            aggregation="max",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="delinquency state as reported before the application",
        ),
        FeatureSpec(
            name="BUREAU_OVERDUE_ACCOUNT_COUNT",
            expr="count(*) FILTER (WHERE b.CREDIT_DAY_OVERDUE > 0)",
            definition="bureau credits currently in arrears",
            aggregation="conditional count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="delinquency state as reported before the application",
        ),
        FeatureSpec(
            name="BUREAU_DAYS_CREDIT_MAX",
            expr="max(b.DAYS_CREDIT)",
            definition="recency of the most recent bureau credit (days, negative)",
            aggregation="max",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="DAYS_CREDIT is bounded at 0 in the data; no future values",
        ),
        FeatureSpec(
            name="BUREAU_DAYS_CREDIT_MIN",
            expr="min(b.DAYS_CREDIT)",
            definition="age of the oldest bureau credit (days, negative)",
            aggregation="min",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="length of credit history known at application",
        ),
        FeatureSpec(
            name="BUREAU_RECENT_12M_COUNT",
            expr="count(*) FILTER (WHERE b.DAYS_CREDIT >= -365)",
            definition="bureau credits opened in the 12 months before application",
            aggregation="windowed count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="credit-seeking intensity; window ends at the application date",
        ),
        FeatureSpec(
            name="BUREAU_RECENT_24M_COUNT",
            expr="count(*) FILTER (WHERE b.DAYS_CREDIT >= -730)",
            definition="bureau credits opened in the 24 months before application",
            aggregation="windowed count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="credit-seeking intensity; window ends at the application date",
        ),
        FeatureSpec(
            name="BUREAU_DURATION_MEAN",
            expr="avg(b.DAYS_CREDIT_ENDDATE - b.DAYS_CREDIT)",
            definition="mean agreed duration of bureau credits (days)",
            aggregation="mean of difference",
            availability="contractual",
            leakage_risk="LOW",
            decision="KEEP",
            reason=(
                "DAYS_CREDIT_ENDDATE can point past the application (max +31,199) "
                "because it is the agreed end of the contract, which is known when "
                "the contract is signed - a scheduled date, not an observed outcome"
            ),
        ),
        FeatureSpec(
            name="BUREAU_PROLONG_SUM",
            expr="sum(b.CNT_CREDIT_PROLONG)",
            definition="total number of times bureau credits were prolonged",
            aggregation="sum",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="prolongation is a distress signal recorded before application",
        ),
        FeatureSpec(
            name="BUREAU_ANNUITY_SUM",
            expr="sum(b.AMT_ANNUITY)",
            definition="total annuity committed to other institutions",
            aggregation="sum",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="existing repayment burden at application time",
        ),
        FeatureSpec(
            name="BUREAU_DAYS_CREDIT_UPDATE_MAX",
            expr="max(b.DAYS_CREDIT_UPDATE)",
            definition="recency of the last bureau refresh for this applicant",
            aggregation="max",
            availability="post-application",
            leakage_risk="LEAKAGE",
            decision="DROP",
            reason=(
                "measured: DAYS_CREDIT_UPDATE reaches +372, i.e. 17 bureau rows "
                "(17 applicants) were refreshed AFTER the application date. The "
                "value would not have existed at scoring time, so the feature is "
                "declared and dropped rather than silently used"
            ),
        ),
    ),
)


# --------------------------------------------------------------------------
# Bureau balance: monthly DPD status of each bureau credit.
# --------------------------------------------------------------------------

_BB_MONTH_ZERO = (
    "shares the MONTHS_BALANCE=0 caveat: month 0 is the bureau's own reporting "
    "month for the application (610,965 of 27.3M rows), known when the file is "
    "pulled, so it is kept rather than trimmed - "
)
_BB_DPD = "bb.STATUS IN ('1', '2', '3', '4', '5')"
_BB_NUMERIC_STATUS = (
    "CASE WHEN bb.STATUS IN ('1', '2', '3', '4', '5') "
    "THEN CAST(bb.STATUS AS INTEGER) ELSE 0 END"
)

BUREAU_BALANCE = SilverBlock(
    name="bureau_balance",
    source_tables=("bureau_balance", "bureau"),
    grain_note=(
        "one row per bureau credit per month; joined to bureau to reach the "
        "applicant, then aggregated"
    ),
    from_clause="{bureau_balance} AS bb JOIN {bureau} AS b USING (SK_ID_BUREAU)",
    features=(
        FeatureSpec(
            name="BB_MONTHS_COUNT",
            expr="count(*)",
            definition="observed bureau-months across all the applicant's credits",
            aggregation="count",
            availability="pre-application",
            leakage_risk="LOW",
            decision="KEEP",
            reason=(
                "MONTHS_BALANCE spans -96..0; month 0 is the application month "
                "(610,965 of 27.3M rows) and is the bureau's own reporting month, "
                "known when the bureau file is pulled"
            ),
        ),
        FeatureSpec(
            name="BB_DPD_MONTHS",
            expr=f"count(*) FILTER (WHERE {_BB_DPD})",
            definition="bureau-months in any days-past-due bucket (status 1-5)",
            aggregation="conditional count",
            availability="pre-application",
            leakage_risk="LOW",
            decision="KEEP",
            reason=(
                _BB_MONTH_ZERO
                + "delinquency history reported before the application"
            ),
        ),
        FeatureSpec(
            name="BB_DPD_RATIO",
            expr=f"count(*) FILTER (WHERE {_BB_DPD}) * 1.0 / count(*)",
            definition="share of observed bureau-months spent delinquent",
            aggregation="ratio",
            availability="pre-application",
            leakage_risk="LOW",
            decision="KEEP",
            reason=(
                _BB_MONTH_ZERO
                + "normalises delinquency by how much history the applicant has"
            ),
        ),
        FeatureSpec(
            name="BB_WORST_STATUS",
            expr=f"max({_BB_NUMERIC_STATUS})",
            definition="worst DPD bucket ever reported (0=none, 5=write-off)",
            aggregation="max",
            availability="pre-application",
            leakage_risk="LOW",
            decision="KEEP",
            reason=(
                _BB_MONTH_ZERO
                + "'C' (closed) and 'X' (unknown) map to 0, not to a DPD level"
            ),
        ),
        FeatureSpec(
            name="BB_STATUS_5_MONTHS",
            expr="count(*) FILTER (WHERE bb.STATUS = '5')",
            definition="bureau-months in the worst bucket (120+ DPD / written off)",
            aggregation="conditional count",
            availability="pre-application",
            leakage_risk="LOW",
            decision="KEEP",
            reason=(
                _BB_MONTH_ZERO
                + "strongest delinquency signal available in the bureau file"
            ),
        ),
        FeatureSpec(
            name="BB_CLOSED_RATIO",
            expr="count(*) FILTER (WHERE bb.STATUS = 'C') * 1.0 / count(*)",
            definition="share of bureau-months where the credit was already closed",
            aggregation="ratio",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="proxy for how much of the history is settled",
        ),
        FeatureSpec(
            name="BB_UNKNOWN_RATIO",
            expr="count(*) FILTER (WHERE bb.STATUS = 'X') * 1.0 / count(*)",
            definition="share of bureau-months with unknown status",
            aggregation="ratio",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="data-quality signal: 21% of all bureau-months are 'X'",
        ),
        FeatureSpec(
            name="BB_RECENT_12M_DPD_MONTHS",
            expr=f"count(*) FILTER (WHERE {_BB_DPD} AND bb.MONTHS_BALANCE >= -12)",
            definition="delinquent bureau-months in the year before application",
            aggregation="windowed conditional count",
            availability="pre-application",
            leakage_risk="LOW",
            decision="KEEP",
            reason=(
                _BB_MONTH_ZERO
                + "recent delinquency weighs more than old delinquency"
            ),
        ),
    ),
)


# --------------------------------------------------------------------------
# Previous applications to Home Credit itself.
# --------------------------------------------------------------------------

PREVIOUS_APPLICATION = SilverBlock(
    name="previous_application",
    source_tables=("previous_application",),
    grain_note="one row per previous Home Credit application; aggregated to the applicant",
    from_clause="{previous_application} AS p",
    features=(
        FeatureSpec(
            name="PREV_COUNT",
            expr="count(*)",
            definition="number of previous applications to this lender",
            aggregation="count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="DAYS_DECISION is strictly negative (max -1)",
        ),
        FeatureSpec(
            name="PREV_APPROVED_COUNT",
            expr="count(*) FILTER (WHERE p.NAME_CONTRACT_STATUS = 'Approved')",
            definition="previous applications that were approved",
            aggregation="conditional count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="decision taken before the current application",
        ),
        FeatureSpec(
            name="PREV_REFUSED_COUNT",
            expr="count(*) FILTER (WHERE p.NAME_CONTRACT_STATUS = 'Refused')",
            definition="previous applications the lender refused",
            aggregation="conditional count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="the lender's own prior risk judgement, known at application",
        ),
        FeatureSpec(
            name="PREV_CANCELED_COUNT",
            expr="count(*) FILTER (WHERE p.NAME_CONTRACT_STATUS = 'Canceled')",
            definition="previous applications cancelled",
            aggregation="conditional count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="decision taken before the current application",
        ),
        FeatureSpec(
            name="PREV_UNUSED_COUNT",
            expr="count(*) FILTER (WHERE p.NAME_CONTRACT_STATUS = 'Unused offer')",
            definition="approved offers the client never drew down",
            aggregation="conditional count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="decision taken before the current application",
        ),
        FeatureSpec(
            name="PREV_APPROVAL_RATE",
            expr="count(*) FILTER (WHERE p.NAME_CONTRACT_STATUS = 'Approved') * 1.0 / count(*)",
            definition="share of previous applications approved",
            aggregation="ratio",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="denominator is the group size, always positive",
        ),
        FeatureSpec(
            name="PREV_REFUSAL_RATE",
            expr="count(*) FILTER (WHERE p.NAME_CONTRACT_STATUS = 'Refused') * 1.0 / count(*)",
            definition="share of previous applications refused",
            aggregation="ratio",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="denominator is the group size, always positive",
        ),
        FeatureSpec(
            name="PREV_AMT_APPLICATION_MEAN",
            expr="avg(p.AMT_APPLICATION)",
            definition="mean amount requested in previous applications",
            aggregation="mean",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="historical request sizes",
        ),
        FeatureSpec(
            name="PREV_AMT_APPLICATION_MAX",
            expr="max(p.AMT_APPLICATION)",
            definition="largest amount ever requested",
            aggregation="max",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="historical request sizes",
        ),
        FeatureSpec(
            name="PREV_AMT_CREDIT_SUM",
            expr="sum(p.AMT_CREDIT)",
            definition="total credit previously granted by this lender",
            aggregation="sum",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="historical granted amounts",
        ),
        FeatureSpec(
            name="PREV_CREDIT_APPLICATION_RATIO",
            expr="sum(p.AMT_CREDIT) / nullif(sum(p.AMT_APPLICATION), 0)",
            definition="how much of what the client asked for was actually granted",
            aggregation="ratio",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="lender's historical willingness to lend to this client",
        ),
        FeatureSpec(
            name="PREV_AMT_ANNUITY_MEAN",
            expr="avg(p.AMT_ANNUITY)",
            definition="mean annuity of previous contracts",
            aggregation="mean",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="historical repayment burden",
        ),
        FeatureSpec(
            name="PREV_RATE_DOWN_PAYMENT_MEAN",
            expr="avg(p.RATE_DOWN_PAYMENT)",
            definition="mean down-payment rate on previous contracts",
            aggregation="mean",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="skin-in-the-game proxy from prior contracts",
        ),
        FeatureSpec(
            name="PREV_CNT_PAYMENT_MEAN",
            expr="avg(p.CNT_PAYMENT)",
            definition="mean agreed term of previous contracts (instalments)",
            aggregation="mean",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="term agreed at the time of each previous contract",
        ),
        FeatureSpec(
            name="PREV_DAYS_DECISION_MAX",
            expr="max(p.DAYS_DECISION)",
            definition="recency of the most recent previous decision (days, negative)",
            aggregation="max",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="DAYS_DECISION max is -1: strictly before the application",
        ),
        FeatureSpec(
            name="PREV_RECENT_12M_COUNT",
            expr="count(*) FILTER (WHERE p.DAYS_DECISION >= -365)",
            definition="applications to this lender in the year before",
            aggregation="windowed count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="recent credit-seeking intensity with this lender",
        ),
        FeatureSpec(
            name="PREV_CONTRACT_TYPE_NUNIQUE",
            expr="count(DISTINCT p.NAME_CONTRACT_TYPE)",
            definition="variety of previous product types",
            aggregation="distinct count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="product mix known at application",
        ),
        FeatureSpec(
            name="PREV_CHANNEL_NUNIQUE",
            expr="count(DISTINCT p.CHANNEL_TYPE)",
            definition="variety of acquisition channels used previously",
            aggregation="distinct count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="channel recorded at the time of each previous application",
        ),
    ),
)


# --------------------------------------------------------------------------
# Instalment payments on previous Home Credit loans - the behavioural core.
# --------------------------------------------------------------------------

_DPD = "(i.DAYS_ENTRY_PAYMENT - i.DAYS_INSTALMENT)"
# greatest() in DuckDB ignores NULLs, so a bare greatest(dpd, 0) would score an
# instalment with no payment date as "0 days late". The CASE keeps it NULL so
# such rows are excluded from the mean instead of counted as punctual.
_LATE_DAYS = f"CASE WHEN {_DPD} IS NULL THEN NULL ELSE greatest({_DPD}, 0) END"
_EARLY_DAYS = f"CASE WHEN {_DPD} IS NULL THEN NULL ELSE greatest(-{_DPD}, 0) END"
_PAY_RATIO = "(i.AMT_PAYMENT / nullif(i.AMT_INSTALMENT, 0))"

INSTALMENTS = SilverBlock(
    name="installments_payments",
    source_tables=("installments_payments",),
    grain_note="one row per instalment payment event; aggregated to the applicant",
    from_clause="{installments_payments} AS i",
    features=(
        FeatureSpec(
            name="INST_COUNT",
            expr="count(*)",
            definition="number of instalment payment events on previous loans",
            aggregation="count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="DAYS_INSTALMENT and DAYS_ENTRY_PAYMENT are both <= -1",
        ),
        FeatureSpec(
            name="INST_DPD_MEAN",
            expr=f"avg({_LATE_DAYS})",
            definition="mean days late per instalment (early payment counts as 0)",
            aggregation="mean of clipped difference",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason=(
                "payment behaviour observed before the application; instalments with "
                "no payment date stay NULL rather than being averaged in as punctual"
            ),
        ),
        FeatureSpec(
            name="INST_DPD_MAX",
            expr=f"max({_LATE_DAYS})",
            definition="worst lateness ever observed on an instalment (days)",
            aggregation="max of clipped difference",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="payment behaviour observed before the application",
        ),
        FeatureSpec(
            name="INST_EARLY_DAYS_MEAN",
            expr=f"avg({_EARLY_DAYS})",
            definition="mean days paid ahead of the due date",
            aggregation="mean of clipped difference",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="paying early is a distinct, favourable behaviour",
        ),
        FeatureSpec(
            name="INST_LATE_COUNT",
            expr=f"count(*) FILTER (WHERE {_DPD} > 0)",
            definition="instalments paid after the due date",
            aggregation="conditional count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="payment behaviour observed before the application",
        ),
        FeatureSpec(
            name="INST_LATE_RATIO",
            expr=f"count(*) FILTER (WHERE {_DPD} > 0) * 1.0 / count(*)",
            definition="share of instalments paid late",
            aggregation="ratio",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="normalises lateness by how many instalments were observed",
        ),
        FeatureSpec(
            name="INST_LATE_30_COUNT",
            expr=f"count(*) FILTER (WHERE {_DPD} > 30)",
            definition="instalments more than 30 days late",
            aggregation="conditional count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="serious-delinquency counter",
        ),
        FeatureSpec(
            name="INST_LATE_60_COUNT",
            expr=f"count(*) FILTER (WHERE {_DPD} > 60)",
            definition="instalments more than 60 days late",
            aggregation="conditional count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="serious-delinquency counter",
        ),
        FeatureSpec(
            name="INST_PAYMENT_RATIO_MEAN",
            expr=f"avg({_PAY_RATIO})",
            definition="mean paid amount as a share of the amount due",
            aggregation="mean of ratio",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="nullif guards zero-value instalments",
        ),
        FeatureSpec(
            name="INST_PAYMENT_RATIO_MIN",
            expr=f"min({_PAY_RATIO})",
            definition="worst single underpayment ratio",
            aggregation="min of ratio",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="captures the single worst payment event",
        ),
        FeatureSpec(
            name="INST_UNDERPAY_COUNT",
            expr="count(*) FILTER (WHERE i.AMT_PAYMENT < i.AMT_INSTALMENT)",
            definition="instalments where less than the due amount was paid",
            aggregation="conditional count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="payment behaviour observed before the application",
        ),
        FeatureSpec(
            name="INST_MISSING_PAYMENT_COUNT",
            expr="count(*) FILTER (WHERE i.AMT_PAYMENT IS NULL)",
            definition="instalment rows with no recorded payment (2,905 dataset-wide)",
            aggregation="conditional count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="a missing payment record is itself informative; kept explicit",
        ),
        FeatureSpec(
            name="INST_AMT_PAYMENT_SUM",
            expr="sum(i.AMT_PAYMENT)",
            definition="total amount repaid on previous loans",
            aggregation="sum",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="cumulative repayment volume before the application",
        ),
        FeatureSpec(
            name="INST_RECENT_12M_LATE_COUNT",
            expr=f"count(*) FILTER (WHERE {_DPD} > 0 AND i.DAYS_INSTALMENT >= -365)",
            definition="late instalments in the year before application",
            aggregation="windowed conditional count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="recent behaviour weighs more than old behaviour",
        ),
    ),
)


# --------------------------------------------------------------------------
# Credit card balances on previous Home Credit revolving products.
# --------------------------------------------------------------------------

_UTILISATION = "(c.AMT_BALANCE / nullif(c.AMT_CREDIT_LIMIT_ACTUAL, 0))"

CREDIT_CARD = SilverBlock(
    name="credit_card_balance",
    source_tables=("credit_card_balance",),
    grain_note="one row per credit card per month; aggregated to the applicant",
    from_clause="{credit_card_balance} AS c",
    features=(
        FeatureSpec(
            name="CC_MONTHS_COUNT",
            expr="count(*)",
            definition="observed card-months",
            aggregation="count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="MONTHS_BALANCE spans -96..-1: strictly before the application",
        ),
        FeatureSpec(
            name="CC_CARD_COUNT",
            expr="count(DISTINCT c.SK_ID_PREV)",
            definition="number of distinct credit cards held",
            aggregation="distinct count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="contracts opened before the application",
        ),
        FeatureSpec(
            name="CC_BALANCE_MEAN",
            expr="avg(c.AMT_BALANCE)",
            definition="mean revolving balance carried",
            aggregation="mean",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="monthly balances observed before the application",
        ),
        FeatureSpec(
            name="CC_BALANCE_MAX",
            expr="max(c.AMT_BALANCE)",
            definition="highest revolving balance ever carried",
            aggregation="max",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="monthly balances observed before the application",
        ),
        FeatureSpec(
            name="CC_LIMIT_MEAN",
            expr="avg(c.AMT_CREDIT_LIMIT_ACTUAL)",
            definition="mean granted card limit",
            aggregation="mean",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="limits set before the application",
        ),
        FeatureSpec(
            name="CC_UTILISATION_MEAN",
            expr=f"avg({_UTILISATION})",
            definition="mean balance-to-limit utilisation",
            aggregation="mean of ratio",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason=(
                "19.6% of card-months have a zero or missing limit; nullif makes "
                "those months NULL instead of infinite"
            ),
        ),
        FeatureSpec(
            name="CC_UTILISATION_MAX",
            expr=f"max({_UTILISATION})",
            definition="peak utilisation ever reached",
            aggregation="max of ratio",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="maxed-out cards are a distress signal",
        ),
        FeatureSpec(
            name="CC_DRAWINGS_ATM_SUM",
            expr="sum(c.AMT_DRAWINGS_ATM_CURRENT)",
            definition="total cash withdrawn at ATMs on the cards",
            aggregation="sum",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="cash-advance behaviour is a known risk marker",
        ),
        FeatureSpec(
            name="CC_DRAWINGS_TOTAL_SUM",
            expr="sum(c.AMT_DRAWINGS_CURRENT)",
            definition="total drawn on the cards",
            aggregation="sum",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="spending volume before the application",
        ),
        FeatureSpec(
            name="CC_MIN_PAYMENT_RATIO_MEAN",
            expr="avg(c.AMT_PAYMENT_CURRENT / nullif(c.AMT_INST_MIN_REGULARITY, 0))",
            definition="mean payment relative to the minimum required payment",
            aggregation="mean of ratio",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="paying only the minimum is a distinct behaviour",
        ),
        FeatureSpec(
            name="CC_SK_DPD_MAX",
            expr="max(c.SK_DPD)",
            definition="worst days-past-due on any card month",
            aggregation="max",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="delinquency observed before the application",
        ),
        FeatureSpec(
            name="CC_SK_DPD_DEF_MAX",
            expr="max(c.SK_DPD_DEF)",
            definition="worst DPD ignoring tolerance amounts",
            aggregation="max",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="stricter delinquency measure than SK_DPD",
        ),
        FeatureSpec(
            name="CC_DPD_MONTHS",
            expr="count(*) FILTER (WHERE c.SK_DPD > 0)",
            definition="card-months spent in arrears",
            aggregation="conditional count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="delinquency observed before the application",
        ),
        FeatureSpec(
            name="CC_ACTIVE_MONTHS",
            expr="count(*) FILTER (WHERE c.NAME_CONTRACT_STATUS = 'Active')",
            definition="card-months with an active contract",
            aggregation="conditional count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="contract status observed before the application",
        ),
        FeatureSpec(
            name="CC_RECENT_12M_UTILISATION_MEAN",
            expr=f"avg({_UTILISATION}) FILTER (WHERE c.MONTHS_BALANCE >= -12)",
            definition="mean utilisation in the year before application",
            aggregation="windowed mean of ratio",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="recent utilisation weighs more than old utilisation",
        ),
    ),
)


# --------------------------------------------------------------------------
# POS / cash loan monthly balances.
# --------------------------------------------------------------------------

POS_CASH = SilverBlock(
    name="POS_CASH_balance",
    source_tables=("POS_CASH_balance",),
    grain_note="one row per previous POS/cash loan per month; aggregated to the applicant",
    from_clause="{POS_CASH_balance} AS s",
    features=(
        FeatureSpec(
            name="POS_MONTHS_COUNT",
            expr="count(*)",
            definition="observed POS/cash contract-months",
            aggregation="count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="MONTHS_BALANCE spans -96..-1: strictly before the application",
        ),
        FeatureSpec(
            name="POS_CONTRACT_COUNT",
            expr="count(DISTINCT s.SK_ID_PREV)",
            definition="number of distinct POS/cash contracts",
            aggregation="distinct count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="contracts opened before the application",
        ),
        FeatureSpec(
            name="POS_SK_DPD_MAX",
            expr="max(s.SK_DPD)",
            definition="worst days-past-due on any POS/cash month",
            aggregation="max",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="delinquency observed before the application",
        ),
        FeatureSpec(
            name="POS_SK_DPD_DEF_MAX",
            expr="max(s.SK_DPD_DEF)",
            definition="worst DPD ignoring tolerance amounts",
            aggregation="max",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="stricter delinquency measure than SK_DPD",
        ),
        FeatureSpec(
            name="POS_DPD_MONTHS",
            expr="count(*) FILTER (WHERE s.SK_DPD > 0)",
            definition="POS/cash months spent in arrears",
            aggregation="conditional count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="delinquency observed before the application",
        ),
        FeatureSpec(
            name="POS_DPD_RATIO",
            expr="count(*) FILTER (WHERE s.SK_DPD > 0) * 1.0 / count(*)",
            definition="share of POS/cash months spent in arrears",
            aggregation="ratio",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="normalises delinquency by observed history length",
        ),
        FeatureSpec(
            name="POS_COMPLETED_MONTHS",
            expr="count(*) FILTER (WHERE s.NAME_CONTRACT_STATUS = 'Completed')",
            definition="contract-months marked completed",
            aggregation="conditional count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="successful completion is a favourable signal",
        ),
        FeatureSpec(
            name="POS_ACTIVE_MONTHS",
            expr="count(*) FILTER (WHERE s.NAME_CONTRACT_STATUS = 'Active')",
            definition="contract-months with an active contract",
            aggregation="conditional count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="contract status observed before the application",
        ),
        FeatureSpec(
            name="POS_INSTALMENT_FUTURE_MIN",
            expr="min(s.CNT_INSTALMENT_FUTURE)",
            definition="fewest instalments remaining on any observed month",
            aggregation="min",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="contractual remaining term as observed before application",
        ),
        FeatureSpec(
            name="POS_RECENT_12M_DPD_MONTHS",
            expr="count(*) FILTER (WHERE s.SK_DPD > 0 AND s.MONTHS_BALANCE >= -12)",
            definition="arrears months in the year before application",
            aggregation="windowed conditional count",
            availability="pre-application",
            leakage_risk="NONE",
            decision="KEEP",
            reason="recent delinquency weighs more than old delinquency",
        ),
    ),
)


SILVER_BLOCKS: tuple[SilverBlock, ...] = (
    BUREAU,
    BUREAU_BALANCE,
    PREVIOUS_APPLICATION,
    INSTALMENTS,
    CREDIT_CARD,
    POS_CASH,
)


def all_features() -> tuple[FeatureSpec, ...]:
    return tuple(feature for block in SILVER_BLOCKS for feature in block.features)


def kept_feature_names() -> tuple[str, ...]:
    return tuple(feature.name for block in SILVER_BLOCKS for feature in block.kept)
