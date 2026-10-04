"""Formula tests: run the generated SQL against hand-built fixtures.

These are the tests that would have caught V0's divergence between
`src/feature_engineering.py` and what the notebook actually computed. Each
expected value below is worked out by hand from the fixture rows, never read
back from the implementation.
"""

from __future__ import annotations

import pytest

duckdb = pytest.importorskip("duckdb")

from credit_risk.features.specs import (  # noqa: E402
    BUREAU,
    BUREAU_BALANCE,
    CREDIT_CARD,
    INSTALMENTS,
    POS_CASH,
    PREVIOUS_APPLICATION,
)


@pytest.fixture
def con():
    connection = duckdb.connect()
    yield connection
    connection.close()


def run_block(con, block, fixtures: dict[str, str]) -> dict:
    """Execute a block's SQL against inline fixture relations, one applicant."""
    sql = block.build_sql({name: f"({query})" for name, query in fixtures.items()})
    frame = con.execute(sql).fetchdf()
    assert len(frame) == 1, "fixtures must describe exactly one applicant"
    return frame.iloc[0].to_dict()


class TestInstalmentFormulas:
    """Five hand-built payment events with known lateness and payment ratios.

    | days_instalment | days_entry | due | paid | DPD  | note              |
    |----------------:|-----------:|----:|-----:|-----:|-------------------|
    |            -100 |       -105 | 100 |  100 |   -5 | paid 5 days early |
    |            -200 |       -190 | 100 |   50 |  +10 | late, underpaid   |
    |            -300 |       -260 | 100 |  100 |  +40 | late > 30         |
    |            -400 |       -330 | 200 |  200 |  +70 | late > 60, old    |
    |             -50 |       NULL | 100 | NULL | NULL | no payment record |
    """

    @pytest.fixture
    def result(self, con):
        fixture = """
            SELECT * FROM (VALUES
                (1, -100, -105, 100.0, 100.0),
                (1, -200, -190, 100.0,  50.0),
                (1, -300, -260, 100.0, 100.0),
                (1, -400, -330, 200.0, 200.0),
                (1,  -50, NULL, 100.0, NULL)
            ) AS t(SK_ID_CURR, DAYS_INSTALMENT, DAYS_ENTRY_PAYMENT, AMT_INSTALMENT, AMT_PAYMENT)
        """
        return run_block(con, INSTALMENTS, {"installments_payments": fixture})

    def test_counts(self, result):
        assert result["INST_COUNT"] == 5
        assert result["INST_LATE_COUNT"] == 3
        assert result["INST_LATE_30_COUNT"] == 2
        assert result["INST_LATE_60_COUNT"] == 1

    def test_late_ratio_is_late_over_all_instalments(self, result):
        assert result["INST_LATE_RATIO"] == pytest.approx(3 / 5)

    def test_lateness_clips_early_payments_to_zero(self, result):
        # mean over the four rows with a payment date: (0 + 10 + 40 + 70) / 4
        assert result["INST_DPD_MEAN"] == pytest.approx(30.0)
        assert result["INST_DPD_MAX"] == pytest.approx(70.0)

    def test_earliness_is_measured_separately(self, result):
        # only the first row is early: (5 + 0 + 0 + 0) / 4
        assert result["INST_EARLY_DAYS_MEAN"] == pytest.approx(1.25)

    def test_payment_ratios(self, result):
        # (1.0 + 0.5 + 1.0 + 1.0) / 4 ; the NULL payment row is excluded by avg
        assert result["INST_PAYMENT_RATIO_MEAN"] == pytest.approx(0.875)
        assert result["INST_PAYMENT_RATIO_MIN"] == pytest.approx(0.5)
        assert result["INST_UNDERPAY_COUNT"] == 1

    def test_missing_payments_are_counted_not_hidden(self, result):
        assert result["INST_MISSING_PAYMENT_COUNT"] == 1
        assert result["INST_AMT_PAYMENT_SUM"] == pytest.approx(450.0)

    def test_recent_window_excludes_the_old_late_instalment(self, result):
        # late rows at -200 and -300 are inside 365 days; the -400 one is not
        assert result["INST_RECENT_12M_LATE_COUNT"] == 2


class TestBureauBalanceFormulas:
    """Status codes: '0'-'5' are DPD buckets, 'C' closed, 'X' unknown."""

    @pytest.fixture
    def result(self, con):
        bureau_balance = """
            SELECT * FROM (VALUES
                (10,  -1, '0'), (10,  -2, '1'), (10,  -3, '5'),
                (10, -20, '2'), (10, -30, 'C'), (10, -40, 'X')
            ) AS t(SK_ID_BUREAU, MONTHS_BALANCE, STATUS)
        """
        bureau = "SELECT * FROM (VALUES (1, 10)) AS t(SK_ID_CURR, SK_ID_BUREAU)"
        return run_block(
            con, BUREAU_BALANCE, {"bureau_balance": bureau_balance, "bureau": bureau}
        )

    def test_month_and_delinquency_counts(self, result):
        assert result["BB_MONTHS_COUNT"] == 6
        # delinquent buckets among '0','1','5','2','C','X' are '1', '5', '2'
        assert result["BB_DPD_MONTHS"] == 3
        assert result["BB_DPD_RATIO"] == pytest.approx(0.5)
        assert result["BB_STATUS_5_MONTHS"] == 1

    def test_status_zero_is_not_delinquent(self, result):
        """'0' means observed and current — it must not count as days past due."""
        no_zero_status = """
            SELECT * FROM (VALUES (10, -1, '0'), (10, -2, '0'))
            AS t(SK_ID_BUREAU, MONTHS_BALANCE, STATUS)
        """
        bureau = "SELECT * FROM (VALUES (1, 10)) AS t(SK_ID_CURR, SK_ID_BUREAU)"
        connection = duckdb.connect()
        try:
            clean = run_block(
                connection,
                BUREAU_BALANCE,
                {"bureau_balance": no_zero_status, "bureau": bureau},
            )
        finally:
            connection.close()
        assert clean["BB_DPD_MONTHS"] == 0
        assert clean["BB_WORST_STATUS"] == 0

    def test_worst_status_maps_letters_to_zero(self, result):
        assert result["BB_WORST_STATUS"] == 5

    def test_closed_and_unknown_shares(self, result):
        assert result["BB_CLOSED_RATIO"] == pytest.approx(1 / 6)
        assert result["BB_UNKNOWN_RATIO"] == pytest.approx(1 / 6)

    def test_recent_window_counts_only_the_last_12_months(self, result):
        # delinquent months at -2 ('1') and -3 ('5') are within 12; -20 ('2') is not
        assert result["BB_RECENT_12M_DPD_MONTHS"] == 2


class TestBureauFormulas:
    @pytest.fixture
    def result(self, con):
        fixture = """
            SELECT * FROM (VALUES
                (1, 'Active',   -100, 10, 1000.0, 400.0, 50.0,  20.0, 1, 'Consumer credit', 100.0, -50.0),
                (1, 'Closed',   -800,  0, 2000.0,   0.0,  0.0,   0.0, 0, 'Credit card',     200.0, -700.0),
                (1, 'Bad debt', -900, 90, 1000.0, 900.0, 90.0, 500.0, 2, 'Consumer credit',  50.0, -880.0)
            ) AS t(SK_ID_CURR, CREDIT_ACTIVE, DAYS_CREDIT, CREDIT_DAY_OVERDUE,
                   AMT_CREDIT_SUM, AMT_CREDIT_SUM_DEBT, AMT_CREDIT_SUM_OVERDUE,
                   AMT_CREDIT_MAX_OVERDUE, CNT_CREDIT_PROLONG, CREDIT_TYPE,
                   AMT_ANNUITY, DAYS_CREDIT_ENDDATE)
        """
        return run_block(con, BUREAU, {"bureau": fixture})

    def test_status_counts(self, result):
        assert result["BUREAU_COUNT"] == 3
        assert result["BUREAU_ACTIVE_COUNT"] == 1
        assert result["BUREAU_CLOSED_COUNT"] == 1
        assert result["BUREAU_BAD_DEBT_COUNT"] == 1
        assert result["BUREAU_ACTIVE_RATIO"] == pytest.approx(1 / 3)

    def test_money_aggregates(self, result):
        assert result["BUREAU_AMT_CREDIT_SUM_TOTAL"] == pytest.approx(4000.0)
        assert result["BUREAU_AMT_CREDIT_SUM_MAX"] == pytest.approx(2000.0)
        assert result["BUREAU_AMT_DEBT_TOTAL"] == pytest.approx(1300.0)
        assert result["BUREAU_DEBT_CREDIT_RATIO"] == pytest.approx(1300 / 4000)
        assert result["BUREAU_AMT_OVERDUE_TOTAL"] == pytest.approx(140.0)
        assert result["BUREAU_AMT_OVERDUE_MAX"] == pytest.approx(500.0)

    def test_delinquency_and_recency(self, result):
        assert result["BUREAU_DAY_OVERDUE_MAX"] == 90
        assert result["BUREAU_OVERDUE_ACCOUNT_COUNT"] == 2
        assert result["BUREAU_DAYS_CREDIT_MAX"] == -100
        assert result["BUREAU_DAYS_CREDIT_MIN"] == -900
        assert result["BUREAU_RECENT_12M_COUNT"] == 1
        assert result["BUREAU_RECENT_24M_COUNT"] == 1

    def test_dropped_feature_is_absent_from_the_output(self, result):
        assert "BUREAU_DAYS_CREDIT_UPDATE_MAX" not in result

    def test_product_mix_and_prolongations(self, result):
        assert result["BUREAU_CREDIT_TYPE_NUNIQUE"] == 2
        assert result["BUREAU_PROLONG_SUM"] == 3
        assert result["BUREAU_ANNUITY_SUM"] == pytest.approx(350.0)

    def test_duration_is_enddate_minus_start(self, result):
        # (-50 - -100), (-700 - -800), (-880 - -900) -> 50, 100, 20
        assert result["BUREAU_DURATION_MEAN"] == pytest.approx((50 + 100 + 20) / 3)


class TestPreviousApplicationFormulas:
    @pytest.fixture
    def result(self, con):
        fixture = """
            SELECT * FROM (VALUES
                (1, 'Approved',     -100, 1000.0,  900.0, 100.0, 0.10, 12, 'Cash loans',     'Country-wide'),
                (1, 'Refused',      -500, 2000.0,    0.0,   0.0, NULL, NULL, 'Cash loans',   'Country-wide'),
                (1, 'Canceled',     -700, 1000.0,    0.0,   0.0, NULL, NULL, 'Revolving loans', 'Stone'),
                (1, 'Unused offer', -900, 1000.0, 1000.0,  50.0, 0.20, 24, 'Cash loans',    'Stone')
            ) AS t(SK_ID_CURR, NAME_CONTRACT_STATUS, DAYS_DECISION, AMT_APPLICATION,
                   AMT_CREDIT, AMT_ANNUITY, RATE_DOWN_PAYMENT, CNT_PAYMENT,
                   NAME_CONTRACT_TYPE, CHANNEL_TYPE)
        """
        return run_block(con, PREVIOUS_APPLICATION, {"previous_application": fixture})

    def test_status_counts_and_rates(self, result):
        assert result["PREV_COUNT"] == 4
        assert result["PREV_APPROVED_COUNT"] == 1
        assert result["PREV_REFUSED_COUNT"] == 1
        assert result["PREV_CANCELED_COUNT"] == 1
        assert result["PREV_UNUSED_COUNT"] == 1
        assert result["PREV_APPROVAL_RATE"] == pytest.approx(0.25)
        assert result["PREV_REFUSAL_RATE"] == pytest.approx(0.25)

    def test_amount_aggregates(self, result):
        assert result["PREV_AMT_APPLICATION_MEAN"] == pytest.approx(1250.0)
        assert result["PREV_AMT_APPLICATION_MAX"] == pytest.approx(2000.0)
        assert result["PREV_AMT_CREDIT_SUM"] == pytest.approx(1900.0)
        assert result["PREV_CREDIT_APPLICATION_RATIO"] == pytest.approx(1900 / 5000)

    def test_means_ignore_nulls(self, result):
        assert result["PREV_RATE_DOWN_PAYMENT_MEAN"] == pytest.approx(0.15)
        assert result["PREV_CNT_PAYMENT_MEAN"] == pytest.approx(18.0)

    def test_recency_and_variety(self, result):
        assert result["PREV_DAYS_DECISION_MAX"] == -100
        assert result["PREV_RECENT_12M_COUNT"] == 1
        assert result["PREV_CONTRACT_TYPE_NUNIQUE"] == 2
        assert result["PREV_CHANNEL_NUNIQUE"] == 2


class TestCreditCardFormulas:
    @pytest.fixture
    def result(self, con):
        fixture = """
            SELECT * FROM (VALUES
                (1, 100,  -1, 500.0, 1000.0, 100.0, 200.0, 50.0, 50.0, 0,  0, 'Active'),
                (1, 100,  -2, 900.0, 1000.0,   0.0, 100.0, 50.0, 25.0, 5,  5, 'Active'),
                (1, 200, -20, 100.0,    0.0,   0.0,   0.0, 10.0, 10.0, 0,  0, 'Completed')
            ) AS t(SK_ID_CURR, SK_ID_PREV, MONTHS_BALANCE, AMT_BALANCE,
                   AMT_CREDIT_LIMIT_ACTUAL, AMT_DRAWINGS_ATM_CURRENT, AMT_DRAWINGS_CURRENT,
                   AMT_INST_MIN_REGULARITY, AMT_PAYMENT_CURRENT, SK_DPD, SK_DPD_DEF,
                   NAME_CONTRACT_STATUS)
        """
        return run_block(con, CREDIT_CARD, {"credit_card_balance": fixture})

    def test_counts(self, result):
        assert result["CC_MONTHS_COUNT"] == 3
        assert result["CC_CARD_COUNT"] == 2
        assert result["CC_ACTIVE_MONTHS"] == 2
        assert result["CC_DPD_MONTHS"] == 1

    def test_zero_limit_month_becomes_null_not_infinity(self, result):
        """19.6% of real card-months have a zero/NULL limit — this must not blow up."""
        # utilisation defined for months 1 and 2 only: (0.5 + 0.9) / 2
        assert result["CC_UTILISATION_MEAN"] == pytest.approx(0.7)
        assert result["CC_UTILISATION_MAX"] == pytest.approx(0.9)

    def test_balances_and_drawings(self, result):
        assert result["CC_BALANCE_MEAN"] == pytest.approx(500.0)
        assert result["CC_BALANCE_MAX"] == pytest.approx(900.0)
        assert result["CC_DRAWINGS_ATM_SUM"] == pytest.approx(100.0)
        assert result["CC_DRAWINGS_TOTAL_SUM"] == pytest.approx(300.0)

    def test_delinquency_maxima(self, result):
        assert result["CC_SK_DPD_MAX"] == 5
        assert result["CC_SK_DPD_DEF_MAX"] == 5

    def test_recent_window(self, result):
        # months -1 and -2 are inside the window, -20 is not
        assert result["CC_RECENT_12M_UTILISATION_MEAN"] == pytest.approx(0.7)


class TestPosCashFormulas:
    @pytest.fixture
    def result(self, con):
        fixture = """
            SELECT * FROM (VALUES
                (1, 100,  -1, 12, 3.0, 'Active',    0, 0),
                (1, 100,  -2, 12, 4.0, 'Active',    7, 7),
                (1, 200, -30, 24, 0.0, 'Completed', 0, 0),
                (1, 200, -31, 24, 1.0, 'Active',    3, 0)
            ) AS t(SK_ID_CURR, SK_ID_PREV, MONTHS_BALANCE, CNT_INSTALMENT,
                   CNT_INSTALMENT_FUTURE, NAME_CONTRACT_STATUS, SK_DPD, SK_DPD_DEF)
        """
        return run_block(con, POS_CASH, {"POS_CASH_balance": fixture})

    def test_counts_and_ratio(self, result):
        assert result["POS_MONTHS_COUNT"] == 4
        assert result["POS_CONTRACT_COUNT"] == 2
        assert result["POS_DPD_MONTHS"] == 2
        assert result["POS_DPD_RATIO"] == pytest.approx(0.5)
        assert result["POS_COMPLETED_MONTHS"] == 1
        assert result["POS_ACTIVE_MONTHS"] == 3

    def test_delinquency_maxima_differ_between_dpd_and_dpd_def(self, result):
        assert result["POS_SK_DPD_MAX"] == 7
        assert result["POS_SK_DPD_DEF_MAX"] == 7

    def test_remaining_term_minimum(self, result):
        assert result["POS_INSTALMENT_FUTURE_MIN"] == pytest.approx(0.0)

    def test_recent_window_excludes_old_arrears(self, result):
        # arrears months: -2 (inside 12) and -31 (outside)
        assert result["POS_RECENT_12M_DPD_MONTHS"] == 1
