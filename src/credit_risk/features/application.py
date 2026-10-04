"""Application-level derived features (row-level, not aggregates).

Declared with the same :class:`~credit_risk.features.specs.FeatureSpec` objects
as the silver aggregates, so they land in the same availability matrix. The
difference is only in rendering: these are scalar expressions evaluated per row,
not grouped aggregations.

V0 computed a similar set inside notebook cells, with two consequences this
module removes: the formulas were never tested, and the `DAYS_EMPLOYED` sentinel
was replaced by a median computed on the full table before splitting.
"""

from __future__ import annotations

from credit_risk.features.specs import FeatureSpec

#: 365243 in DAYS_EMPLOYED means "not employed"; it is not a duration.
#: 18.01% of applications carry it (measured, reports/data/bronze_report.md).
DAYS_EMPLOYED_SENTINEL = 365243
_EMPLOYED = f"nullif(a.DAYS_EMPLOYED, {DAYS_EMPLOYED_SENTINEL})"

_EXT_SOURCES = ("a.EXT_SOURCE_1", "a.EXT_SOURCE_2", "a.EXT_SOURCE_3")
_EXT_LIST = f"list_filter([{', '.join(_EXT_SOURCES)}], x -> x IS NOT NULL)"

_DOCUMENT_FLAGS = tuple(f"a.FLAG_DOCUMENT_{i}" for i in range(2, 22))
_DOCUMENT_SUM = " + ".join(f"coalesce({flag}, 0)" for flag in _DOCUMENT_FLAGS)


APPLICATION_FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec(
        name="FLAG_DAYS_EMPLOYED_ANOMALY",
        expr=f"CAST(a.DAYS_EMPLOYED = {DAYS_EMPLOYED_SENTINEL} AS INTEGER)",
        definition="1 when DAYS_EMPLOYED carries the not-employed sentinel 365243",
        aggregation="row-level indicator",
        availability="pre-application",
        leakage_risk="NONE",
        decision="KEEP",
        reason=(
            "the sentinel itself is informative (18.01% of applications); it is "
            "surfaced as an explicit flag instead of being imputed away as V0 did"
        ),
    ),
    FeatureSpec(
        name="EMPLOYED_YEARS",
        expr=f"-{_EMPLOYED} / 365.25",
        definition="years of employment, NULL when the not-employed sentinel is set",
        aggregation="row-level derivation",
        availability="pre-application",
        leakage_risk="NONE",
        decision="KEEP",
        reason="nullif removes the sentinel so it can never be averaged as 1000 years",
    ),
    FeatureSpec(
        name="AGE_YEARS",
        expr="-a.DAYS_BIRTH / 365.25",
        definition="applicant age in years at application",
        aggregation="row-level derivation",
        availability="pre-application",
        leakage_risk="NONE",
        decision="KEEP",
        reason="DAYS_BIRTH is bounded at -7489: always strictly before the application",
    ),
    FeatureSpec(
        name="EMPLOYED_LIFE_RATIO",
        expr=f"{_EMPLOYED} / nullif(a.DAYS_BIRTH, 0)",
        definition="share of life spent in the current employment",
        aggregation="row-level ratio",
        availability="pre-application",
        leakage_risk="NONE",
        decision="KEEP",
        reason="sentinel-aware numerator; nullif guards a zero birth offset",
    ),
    FeatureSpec(
        name="CREDIT_INCOME_RATIO",
        expr="a.AMT_CREDIT / nullif(a.AMT_INCOME_TOTAL, 0)",
        definition="requested credit as a multiple of annual income",
        aggregation="row-level ratio",
        availability="pre-application",
        leakage_risk="NONE",
        decision="KEEP",
        reason="both terms are stated on the application form itself",
    ),
    FeatureSpec(
        name="ANNUITY_INCOME_RATIO",
        expr="a.AMT_ANNUITY / nullif(a.AMT_INCOME_TOTAL, 0)",
        definition="repayment burden: annuity as a share of annual income",
        aggregation="row-level ratio",
        availability="pre-application",
        leakage_risk="NONE",
        decision="KEEP",
        reason="the classic affordability measure; both terms are on the form",
    ),
    FeatureSpec(
        name="CREDIT_TERM",
        expr="a.AMT_ANNUITY / nullif(a.AMT_CREDIT, 0)",
        definition="annuity over credit, i.e. the implied repayment rate per period",
        aggregation="row-level ratio",
        availability="pre-application",
        leakage_risk="NONE",
        decision="KEEP",
        reason=(
            "V0 called the inverse of this CREDIT_DURATION and its src/ module "
            "disagreed with its notebook; here the formula is fixed and tested"
        ),
    ),
    FeatureSpec(
        name="CREDIT_GOODS_RATIO",
        expr="a.AMT_CREDIT / nullif(a.AMT_GOODS_PRICE, 0)",
        definition="credit granted relative to the price of the financed goods",
        aggregation="row-level ratio",
        availability="pre-application",
        leakage_risk="NONE",
        decision="KEEP",
        reason="278 applications have a null or zero goods price; nullif keeps those NULL",
    ),
    FeatureSpec(
        name="DOWN_PAYMENT_RATIO",
        expr="(a.AMT_GOODS_PRICE - a.AMT_CREDIT) / nullif(a.AMT_GOODS_PRICE, 0)",
        definition="implied down payment as a share of the goods price",
        aggregation="row-level ratio",
        availability="pre-application",
        leakage_risk="NONE",
        decision="KEEP",
        reason="skin in the game; negative values mean credit exceeds the goods price",
    ),
    FeatureSpec(
        name="INCOME_PER_PERSON",
        expr="a.AMT_INCOME_TOTAL / nullif(a.CNT_FAM_MEMBERS, 0)",
        definition="household income per family member",
        aggregation="row-level ratio",
        availability="pre-application",
        leakage_risk="NONE",
        decision="KEEP",
        reason="2 applications report zero or null family members; nullif guards them",
    ),
    FeatureSpec(
        name="CREDIT_PER_PERSON",
        expr="a.AMT_CREDIT / nullif(a.CNT_FAM_MEMBERS, 0)",
        definition="requested credit per family member",
        aggregation="row-level ratio",
        availability="pre-application",
        leakage_risk="NONE",
        decision="KEEP",
        reason="normalises the request by household size",
    ),
    FeatureSpec(
        name="CHILDREN_RATIO",
        expr="a.CNT_CHILDREN / nullif(a.CNT_FAM_MEMBERS, 0)",
        definition="children as a share of the household",
        aggregation="row-level ratio",
        availability="pre-application",
        leakage_risk="NONE",
        decision="KEEP",
        reason="dependency proxy stated on the application form",
    ),
    FeatureSpec(
        name="EXT_SOURCE_MEAN",
        expr=f"list_avg({_EXT_LIST})",
        definition="mean of the available external risk scores",
        aggregation="row-level reduction",
        availability="pre-application",
        leakage_risk="LOW",
        decision="KEEP",
        reason=(
            "the three external scores are undocumented third-party values whose "
            "construction cannot be audited (KNOWN_LIMITATIONS §2); they are the "
            "strongest predictors in the dataset and are kept, but the opacity is "
            "recorded rather than ignored. Nulls are filtered, not zero-filled: "
            "EXT_SOURCE_1 is missing on 56.4% of applications"
        ),
    ),
    FeatureSpec(
        name="EXT_SOURCE_MIN",
        expr=f"list_min({_EXT_LIST})",
        definition="weakest available external risk score",
        aggregation="row-level reduction",
        availability="pre-application",
        leakage_risk="LOW",
        decision="KEEP",
        reason="same opacity caveat as EXT_SOURCE_MEAN; the worst score carries signal",
    ),
    FeatureSpec(
        name="EXT_SOURCE_MAX",
        expr=f"list_max({_EXT_LIST})",
        definition="strongest available external risk score",
        aggregation="row-level reduction",
        availability="pre-application",
        leakage_risk="LOW",
        decision="KEEP",
        reason="same opacity caveat as EXT_SOURCE_MEAN",
    ),
    FeatureSpec(
        name="EXT_SOURCE_COUNT",
        expr=f"len({_EXT_LIST})",
        definition="how many of the three external scores are present",
        aggregation="row-level count",
        availability="pre-application",
        leakage_risk="NONE",
        decision="KEEP",
        reason=(
            "missingness of an external score is itself informative and must be "
            "modelled explicitly rather than hidden by imputation"
        ),
    ),
    FeatureSpec(
        name="DOCUMENT_COUNT",
        expr=_DOCUMENT_SUM,
        definition="number of supporting documents provided (FLAG_DOCUMENT_2..21)",
        aggregation="row-level sum",
        availability="pre-application",
        leakage_risk="NONE",
        decision="KEEP",
        reason="documents are submitted with the application",
    ),
    FeatureSpec(
        name="CONTACT_COUNT",
        expr=(
            "coalesce(a.FLAG_MOBIL, 0) + coalesce(a.FLAG_EMP_PHONE, 0) + "
            "coalesce(a.FLAG_WORK_PHONE, 0) + coalesce(a.FLAG_CONT_MOBILE, 0) + "
            "coalesce(a.FLAG_PHONE, 0) + coalesce(a.FLAG_EMAIL, 0)"
        ),
        definition="number of contact channels the applicant provided",
        aggregation="row-level sum",
        availability="pre-application",
        leakage_risk="NONE",
        decision="KEEP",
        reason="contactability proxy recorded on the application form",
    ),
    FeatureSpec(
        name="REGION_MISMATCH_COUNT",
        expr=(
            "coalesce(a.REG_REGION_NOT_LIVE_REGION, 0) + "
            "coalesce(a.REG_REGION_NOT_WORK_REGION, 0) + "
            "coalesce(a.LIVE_REGION_NOT_WORK_REGION, 0) + "
            "coalesce(a.REG_CITY_NOT_LIVE_CITY, 0) + "
            "coalesce(a.REG_CITY_NOT_WORK_CITY, 0) + "
            "coalesce(a.LIVE_CITY_NOT_WORK_CITY, 0)"
        ),
        definition="how many registered/living/working locations disagree",
        aggregation="row-level sum",
        availability="pre-application",
        leakage_risk="NONE",
        decision="KEEP",
        reason="address-stability proxy derived from the form's own flags",
    ),
    FeatureSpec(
        name="YEARS_LAST_PHONE_CHANGE",
        expr="-a.DAYS_LAST_PHONE_CHANGE / 365.25",
        definition="years since the applicant last changed phone number",
        aggregation="row-level derivation",
        availability="pre-application",
        leakage_risk="NONE",
        decision="KEEP",
        reason="DAYS_LAST_PHONE_CHANGE max is 0: never after the application",
    ),
)


def application_select_sql(relation: str, target: bool = True) -> str:
    """SELECT that returns every raw application column plus the derived ones."""
    derived = ",\n       ".join(
        feature.select_expr()
        for feature in APPLICATION_FEATURES
        if feature.decision == "KEEP"
    )
    columns = "a.*" if target else "a.* EXCLUDE (TARGET)"
    return f"SELECT {columns},\n       {derived}\nFROM {relation} AS a"
