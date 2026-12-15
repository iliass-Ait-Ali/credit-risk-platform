"""Profile the converted Freddie Mac CRT data: checks, portfolio aggregates, roll rates.

    python scripts/freddie_crt_profile.py            # needs scripts/freddie_crt_ingest.py first

Reads the VARCHAR Parquet written by the ingest, writes a typed copy of the columns whose
meaning was verified (``data/freddie/interim/crt_typed``, git-ignored), then:

1. runs cross-checks that *test* the inferred column meanings on the full data;
2. writes small aggregate tables to ``reports/freddie/``.

No loan-level value is written to ``reports/``. Every published cell with fewer than
``MIN_CELL`` loans is blanked, so a breakdown cannot isolate a handful of borrowers.
Nothing here fits a model or defines a default target.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import duckdb
import pandas as pd
from credit_risk.config.paths import PATHS
from credit_risk.freddie.crt import COLUMNS, MIN_CELL
from credit_risk.utils.logging import get_logger

logger = get_logger(__name__)

RAW = PATHS.data / "freddie" / "interim" / "crt"
TYPED = PATHS.data / "freddie" / "interim" / "crt_typed"
OUT = PATHS.reports / "freddie"


def posix(path: Path) -> str:
    return str(path).replace("\\", "/")


def months(col: str) -> str:
    """YYYYMM integer column -> a running month index."""
    return f"(({col} // 100) * 12 + {col} % 100)"


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET memory_limit='6GB'")
    con.execute("SET threads=6")
    tmp = RAW / "_duckdb_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory='{posix(tmp)}'")
    return con


def build_typed(con: duckdb.DuckDBPyConnection) -> None:
    """Typed copy of the verified columns. Sentinels (9999 FICO, 999 DTI) become NULL."""
    if (TYPED / "loans").exists() and any((TYPED / "loans").iterdir()):
        logger.info("typed copy exists; reusing %s", TYPED)
        return
    TYPED.mkdir(parents=True, exist_ok=True)
    logger.info("building the typed copy")
    con.execute(
        f"""COPY (
        SELECT TRY_CAST(c01 AS INTEGER) AS period, c02 AS deal, c03 AS loan_id,
               TRY_CAST(substr(c02, 1, 2) AS INTEGER) AS deal_year,
               c06 AS state, c07 AS zip3,
               TRY_CAST(c09 AS INTEGER) AS first_pmt, TRY_CAST(c10 AS INTEGER) AS maturity,
               TRY_CAST(c11 AS INTEGER) AS term, TRY_CAST(c12 AS DOUBLE) AS rate0,
               TRY_CAST(c13 AS DOUBLE) AS upb0, TRY_CAST(c14 AS DOUBLE) AS upb_issuance,
               c15 AS purpose, c16 AS channel, c17 AS property_type, c19 AS occupancy,
               TRY_CAST(NULLIF(c23, '9999') AS INTEGER) AS fico,
               TRY_CAST(c24 AS INTEGER) AS ltv, TRY_CAST(c25 AS INTEGER) AS cltv,
               TRY_CAST(NULLIF(c26, '999') AS INTEGER) AS dti,
               TRY_CAST(c34 AS INTEGER) AS age, TRY_CAST(c35 AS INTEGER) AS rem_legal,
               c37 AS status,
               CASE WHEN c37 = 'RA' THEN 99 ELSE TRY_CAST(c37 AS INTEGER) END AS status_months,
               c38 AS history, TRY_CAST(c39 AS DOUBLE) AS rate_now, TRY_CAST(c40 AS DOUBLE) AS upb_now,
               c43 AS zb_code, TRY_CAST(c44 AS INTEGER) AS zb_date,
               TRY_CAST(c48 AS INTEGER) AS last_paid, (c43 IS NULL) AS active,
               source_file
        FROM read_parquet('{posix(RAW)}/period=*/lld.parquet', hive_partitioning=false))
        TO '{posix(TYPED / "loans")}' (FORMAT PARQUET, COMPRESSION ZSTD, PARTITION_BY (period),
        OVERWRITE_OR_IGNORE)"""
    )


def view_typed(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        f"CREATE OR REPLACE VIEW loans AS SELECT * FROM "
        f"read_parquet('{posix(TYPED / 'loans')}/period=*/*.parquet', hive_partitioning=true)"
    )
    con.execute(
        f"CREATE OR REPLACE VIEW raw AS SELECT * FROM "
        f"read_parquet('{posix(RAW)}/period=*/lld.parquet', hive_partitioning=false)"
    )


def suppress(frame: pd.DataFrame, count_col: str, value_cols: list[str]) -> pd.DataFrame:
    """Blank the value columns of any row whose loan count is below MIN_CELL."""
    frame = frame.copy()
    small = frame[count_col] < MIN_CELL
    frame.loc[small, value_cols] = pd.NA
    frame["suppressed"] = small
    return frame


# ------------------------------------------------------------------------- checks ----


def verdict(rate: float, threshold: float) -> str:
    return "PASS" if rate >= threshold else "REVIEW"


def run_checks(con: duckdb.DuckDBPyConnection, periods: list[int]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    def add(name: str, what: str, ok: int, total: int, threshold: float, note: str = "") -> None:
        rate = ok / total if total else float("nan")
        rows.append(
            {
                "check": name,
                "what_it_tests": what,
                "passed": int(ok),
                "total": int(total),
                "rate": rate,
                "threshold": threshold,
                "verdict": verdict(rate, threshold),
                "note": note,
            }
        )
        logger.info(
            "check %-34s %12d / %-12d %6.2f%%  %s", name, ok, total, 100 * rate, rows[-1]["verdict"]
        )

    one = lambda sql: con.execute(sql).fetchone()  # noqa: E731

    ok, total = one(
        "SELECT sum((c01 = substr(regexp_extract(source_file, '_(\\d{8})_', 1), 1, 6))::INT), count(*) FROM raw"
    )
    add(
        "period_matches_file",
        "reporting period column equals the release month in the file name",
        ok,
        total,
        1.0,
    )
    ok, total = one("SELECT sum((c02 = split_part(source_file, '_', 1))::INT), count(*) FROM raw")
    add("deal_matches_file", "deal column equals the file-name prefix", ok, total, 1.0)

    dup = 0
    for p in periods:  # per period keeps the DISTINCT in memory
        dup += one(
            f"SELECT count(*) - count(DISTINCT (deal, loan_id)) FROM loans WHERE period = {p}"
        )[0]
    add(
        "loan_key_unique_per_period",
        "(deal, loan id) is unique within a reporting period",
        (one("SELECT count(*) FROM loans")[0] - dup),
        one("SELECT count(*) FROM loans")[0],
        1.0,
    )

    ok, total = one(
        f"SELECT sum(({months('maturity')} - {months('first_pmt')} - term = -1)::INT), count(*) FROM loans"
    )
    add(
        "maturity_is_first_payment_plus_term",
        "maturity month = first payment month + term - 1",
        ok,
        total,
        0.98,
        "the remainder are consistent with term extensions on modified loans",
    )
    ok, total = one(
        f"SELECT sum(({months('period')} - {months('first_pmt')} - age IN (0, 1))::INT), count(*) FROM loans WHERE active"
    )
    add(
        "age_equals_months_since_first_payment",
        "loan age = months since first payment (active loans)",
        ok,
        total,
        0.95,
    )
    ok, total = one(
        f"SELECT sum((rem_legal = {months('maturity')} - {months('period')} + 1)::INT), count(*) FROM loans WHERE active"
    )
    add(
        "remaining_legal_months",
        "remaining months to legal maturity = maturity - period + 1 (active loans)",
        ok,
        total,
        0.99,
    )
    ok, total = one(
        "SELECT sum((status = right(history, 2))::INT), count(*) FROM loans WHERE right(history, 2) <> 'XX'"
    )
    add(
        "status_equals_last_history_code",
        "delinquency status = newest code of the history",
        ok,
        total,
        0.999,
    )
    ok, total = one("SELECT sum(((upb_now > 0) = active)::INT), count(*) FROM loans")
    add(
        "balance_positive_iff_active",
        "current balance > 0 exactly when no zero-balance code is set",
        ok,
        total,
        0.9999,
    )
    ok, total = one("SELECT sum((cltv >= ltv)::INT), count(*) FROM loans")
    add("cltv_not_below_ltv", "combined LTV >= LTV", ok, total, 0.999)
    ok, total = one(
        "SELECT sum(((fico IS NULL) OR (fico BETWEEN 300 AND 850))::INT), count(*) FROM loans"
    )
    add("credit_score_in_range", "credit score is 300-850 or the 9999 sentinel", ok, total, 0.999)
    ok, total = one("SELECT sum((rate_now = rate0)::INT), count(*) FROM loans")
    add(
        "current_rate_equals_original",
        "fixed-rate loans keep their note rate",
        ok,
        total,
        0.99,
        "the remainder are consistent with rate modifications",
    )
    ok, total = one("SELECT sum((upb0 >= upb_issuance - 0.01)::INT), count(*) FROM loans")
    add(
        "original_upb_covers_issuance_upb",
        "original balance >= balance at issuance",
        ok,
        total,
        0.999,
    )

    # --- consecutive-month checks, one pair of periods at a time ---------------------------
    keys = (
        "shift_ok",
        "shift_n",
        "delinq_ok",
        "delinq_n",
        "age_ok",
        "balance_rises",
        "balance_n",
        "frozen_ok",
        "frozen_n",
        "code_same",
        "a_active",
        "a_present",
    )
    pair = dict.fromkeys(keys, 0)
    for p0, p1 in zip(periods, periods[1:], strict=False):
        if _month_index(p1) - _month_index(p0) != 1:
            continue
        con.execute(
            f"""CREATE OR REPLACE TEMP TABLE pr AS
            SELECT a.active a_act, b.active b_act, a.history ah, b.history bh, a.age aa, b.age ba,
                   a.upb_now au, b.upb_now bu, a.zb_code az, b.zb_code bz
            FROM loans a LEFT JOIN loans b ON a.deal = b.deal AND a.loan_id = b.loan_id AND b.period = {p1}
            WHERE a.period = {p0}"""
        )
        counts = one(
            """SELECT
              sum((a_act AND b_act AND substr(ah, 3) = substr(bh, 1, 46))::INT),
              sum((a_act AND b_act)::INT),
              sum((a_act AND b_act AND regexp_matches(ah, '[1-9]|RA') AND substr(ah, 3) = substr(bh, 1, 46))::INT),
              sum((a_act AND b_act AND regexp_matches(ah, '[1-9]|RA'))::INT),
              sum((a_act AND b_act AND ba - aa = 1)::INT),
              sum((a_act AND b_act AND bu > au + 0.005 AND au > 0)::INT),
              sum((a_act AND b_act AND au > 0)::INT),
              sum((NOT a_act AND NOT b_act AND ah = bh AND aa = ba AND au = bu)::INT),
              sum((NOT a_act AND NOT b_act)::INT),
              sum((NOT a_act AND NOT b_act AND az = bz)::INT),
              sum(a_act::INT),
              sum((a_act AND b_act IS NOT NULL)::INT)
            FROM pr"""
        )
        for index, key in enumerate(keys):
            pair[key] += int(counts[index] or 0)

    add(
        "history_shifts_one_code_newest_last",
        "active loans: last month's history minus its oldest code = this month's minus its newest",
        pair["shift_ok"],
        pair["shift_n"],
        0.999,
        "this is what fixes the direction of time in the 24 x 2-character history",
    )
    add(
        "history_shift_on_delinquent_loans",
        "same test, only loans with a delinquency code or REO in the history",
        pair["delinq_ok"],
        pair["delinq_n"],
        0.99,
    )
    add(
        "age_advances_one_per_month",
        "active loans age by exactly one month between consecutive releases",
        pair["age_ok"],
        pair["shift_n"],
        0.999,
    )
    add(
        "balance_does_not_rise",
        "an active loan's balance never rises month to month",
        pair["balance_n"] - pair["balance_rises"],
        pair["balance_n"],
        0.9999,
        "a rise is consistent with a capitalised modification",
    )
    add(
        "terminated_records_are_frozen",
        "once terminated, history, age and balance are identical in every later release",
        pair["frozen_ok"],
        pair["frozen_n"],
        0.9999,
    )
    add(
        "termination_code_never_changes",
        "a zero-balance code, once set, is unchanged",
        pair["code_same"],
        pair["frozen_n"],
        0.9999,
    )
    add(
        "active_loans_stay_in_next_release",
        "a loan that is active in one release is present in the next",
        pair["a_present"],
        pair["a_active"],
        0.999,
        "a deal's loans vanishing would break a monthly panel",
    )
    return pd.DataFrame(rows)


def _month_index(period: int) -> int:
    return (period // 100) * 12 + period % 100


# --------------------------------------------------------------------- aggregates ----


def wavg(col: str) -> str:
    return f"sum({col} * upb_now) / nullif(sum(upb_now) FILTER (WHERE {col} IS NOT NULL), 0)"


def by_month(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    df = con.execute(
        f"""SELECT period, count(*) AS rows, count(DISTINCT deal) AS deals,
        count(*) FILTER (WHERE active) AS active_loans, count(*) FILTER (WHERE NOT active) AS terminated_loans,
        sum(upb_now) AS current_upb,
        {wavg("fico")} AS wa_fico, {wavg("ltv")} AS wa_ltv, {wavg("dti")} AS wa_dti, {wavg("rate_now")} AS wa_rate,
        count(*) FILTER (WHERE active AND status_months = 1) AS dq_30,
        count(*) FILTER (WHERE active AND status_months = 2) AS dq_60,
        count(*) FILTER (WHERE active AND status_months BETWEEN 3 AND 98) AS dq_90_plus,
        count(*) FILTER (WHERE active AND status_months = 99) AS reo
        FROM loans GROUP BY period ORDER BY period"""
    ).df()
    df["serious_dq_rate"] = (df["dq_90_plus"] + df["reo"]) / df["active_loans"]
    df["dq_30_rate"] = df["dq_30"] / df["active_loans"]
    return suppress(
        df,
        "active_loans",
        ["current_upb", "wa_fico", "wa_ltv", "wa_dti", "wa_rate", "serious_dq_rate", "dq_30_rate"],
    )


def by_deal(con: duckdb.DuckDBPyConnection, latest: int) -> pd.DataFrame:
    df = con.execute(
        f"""SELECT deal, any_value(deal_year) AS deal_year, count(*) AS rows_in_release,
        count(*) FILTER (WHERE active) AS active_loans,
        1 - count(*) FILTER (WHERE active) * 1.0 / count(*) AS terminated_share,
        sum(upb_now) AS current_upb,
        {wavg("fico")} AS wa_fico, {wavg("ltv")} AS wa_ltv, {wavg("dti")} AS wa_dti, {wavg("rate_now")} AS wa_rate,
        count(*) FILTER (WHERE active AND status_months >= 3) * 1.0 / nullif(count(*) FILTER (WHERE active), 0) AS serious_dq_rate
        FROM loans WHERE period = {latest} GROUP BY deal ORDER BY deal"""
    ).df()
    return suppress(
        df,
        "active_loans",
        ["current_upb", "wa_fico", "wa_ltv", "wa_dti", "wa_rate", "serious_dq_rate"],
    )


BANDS = {
    "FICO": (
        "fico",
        [
            (0, 659, "<660"),
            (660, 699, "660-699"),
            (700, 739, "700-739"),
            (740, 779, "740-779"),
            (780, 900, "780+"),
        ],
    ),
    "LTV": (
        "ltv",
        [
            (0, 60, "<=60"),
            (61, 70, "61-70"),
            (71, 80, "71-80"),
            (81, 90, "81-90"),
            (91, 95, "91-95"),
            (96, 999, ">95"),
        ],
    ),
    "DTI": (
        "dti",
        [
            (0, 30, "<=30"),
            (31, 36, "31-36"),
            (37, 43, "37-43"),
            (44, 50, "44-50"),
            (51, 998, ">50"),
        ],
    ),
}


def distributions(con: duckdb.DuckDBPyConnection, latest: int) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for dim, (col, bands) in BANDS.items():
        case = " ".join(
            f"WHEN {col} BETWEEN {lo} AND {hi} THEN '{label}'" for lo, hi, label in bands
        )
        parts.append(
            con.execute(
                f"""SELECT '{dim}' AS dimension, CASE {case} ELSE 'unavailable' END AS bucket, count(*) AS loans, sum(upb_now) AS upb
            FROM loans WHERE period = {latest} AND active GROUP BY 2"""
            ).df()
        )
    for dim, col in (
        ("Purpose", "purpose"),
        ("Occupancy", "occupancy"),
        ("Property type", "property_type"),
        ("Channel", "channel"),
        ("State (top 12)", "state"),
    ):
        df = con.execute(
            f"""SELECT '{dim}' AS dimension, coalesce({col}, 'unavailable') AS bucket, count(*) AS loans, sum(upb_now) AS upb
            FROM loans WHERE period = {latest} AND active GROUP BY 2 ORDER BY 3 DESC"""
        ).df()
        parts.append(df.head(12) if dim.startswith("State") else df)
    out = pd.concat(parts, ignore_index=True)
    out["share"] = out["loans"] / out.groupby("dimension")["loans"].transform("sum")
    return suppress(out, "loans", ["upb", "share"])


def roll_rates(con: duckdb.DuckDBPyConnection, periods: list[int]) -> pd.DataFrame:
    """Month-over-month status transitions for active loans, pooled over every consecutive pair."""
    frames = []
    for p0, p1 in zip(periods, periods[1:], strict=False):
        if _month_index(p1) - _month_index(p0) != 1:
            continue
        frames.append(
            con.execute(
                f"""SELECT
              CASE WHEN a.status_months = 0 THEN 'current' WHEN a.status_months = 1 THEN '30 days' WHEN a.status_months = 2 THEN '60 days'
                   WHEN a.status_months = 99 THEN 'REO' ELSE '90+ days' END AS from_status,
              CASE WHEN b.active IS NULL THEN 'missing'
                   WHEN NOT b.active AND b.zb_code = '01' THEN 'terminated 01'
                   WHEN NOT b.active THEN 'terminated other'
                   WHEN b.status_months = 0 THEN 'current' WHEN b.status_months = 1 THEN '30 days' WHEN b.status_months = 2 THEN '60 days'
                   WHEN b.status_months = 99 THEN 'REO' ELSE '90+ days' END AS to_status,
              count(*) AS loans
            FROM loans a LEFT JOIN loans b ON a.deal = b.deal AND a.loan_id = b.loan_id AND b.period = {p1}
            WHERE a.period = {p0} AND a.active AND a.status_months IS NOT NULL GROUP BY 1, 2"""
            ).df()
        )
    df = pd.concat(frames).groupby(["from_status", "to_status"], as_index=False)["loans"].sum()
    totals = df.groupby("from_status")["loans"].transform("sum")
    df["share_of_from"] = df["loans"] / totals
    return suppress(df, "loans", ["share_of_from"])


def loss_fields(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """How sparsely are the disposition / loss-looking columns populated, and for which exits?"""
    cols = [i for i in list(range(45, 59)) + list(range(64, 71)) + [81, 82, 83]]
    selects = ", ".join(
        f"count(c{i:02d}) AS nn{i:02d}, count(c{i:02d}) FILTER (WHERE c43 IN ('03','09','96','98')) AS nn_exit{i:02d}"
        for i in cols
    )
    r = con.execute(
        f"SELECT count(*) total, count(*) FILTER (WHERE c43 IN ('03','09','96','98')) exits, {selects} FROM raw"
    ).fetchone()
    total, exits = r[0], r[1]
    rows = []
    for k, i in enumerate(cols):
        non_null, in_exit = r[2 + 2 * k], r[3 + 2 * k]
        rows.append(
            {
                "column": f"c{i:02d}",
                "rows_populated": non_null,
                "share_of_all_rows": non_null / total,
                "populated_on_non_voluntary_exits": in_exit,
                "share_of_non_voluntary_exits": in_exit / exits if exits else None,
            }
        )
    df = pd.DataFrame(rows)
    df.attrs["total_rows"], df.attrs["non_voluntary_exit_rows"] = int(total), int(exits)
    return df


def column_profile(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    exprs = ", ".join(
        f"count(c{i:02d}) AS n{i:02d}, approx_count_distinct(c{i:02d}) AS d{i:02d}"
        for i in range(1, 91)
    )
    r = con.execute(f"SELECT count(*), {exprs} FROM raw").fetchone()
    total = r[0]
    rows = []
    for spec in COLUMNS:
        n, d = r[1 + 2 * (spec.index - 1)], r[2 + 2 * (spec.index - 1)]
        top = ""
        if 0 < d <= 12:
            vals = con.execute(
                f"SELECT {spec.key}, count(*) FROM raw WHERE {spec.key} IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT 6"
            ).fetchall()
            top = "; ".join(f"{v}={c / total:.1%}" for v, c in vals)
        rows.append(
            {
                "position": spec.index,
                "inferred_name": spec.name,
                "confidence": spec.confidence,
                "meaning": spec.meaning,
                "evidence": spec.evidence,
                "populated_share": n / total,
                "distinct_values": int(d),
                "top_values": top,
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    started = time.time()
    if not (RAW / "manifest.json").exists():
        raise SystemExit("run scripts/freddie_crt_ingest.py first")
    con = connect()
    build_typed(con)
    view_typed(con)
    periods = [r[0] for r in con.execute("SELECT DISTINCT period FROM loans ORDER BY 1").fetchall()]
    latest = periods[-1]
    logger.info("periods %s", periods)

    checks = run_checks(con, periods)
    month = by_month(con)
    deal = by_deal(con, latest)
    dist = distributions(con, latest)
    roll = roll_rates(con, periods)
    loss = loss_fields(con)
    cols = column_profile(con)

    OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in {
        "crt_checks": checks,
        "crt_by_month": month,
        "crt_by_deal": deal,
        "crt_distributions": dist,
        "crt_roll_rates": roll,
        "crt_loss_fields": loss,
        "crt_columns": cols,
    }.items():
        frame.to_csv(OUT / f"{name}.csv", index=False)

    ingest = json.loads((PATHS.reports / "freddie" / "crt_ingest.json").read_text(encoding="utf-8"))
    latest_row = month[month["period"] == latest].iloc[0]
    profile = {
        "generated_at": pd.Timestamp.now("UTC").isoformat(timespec="seconds"),
        "latest_period": latest,
        "periods": periods,
        "ingest": {
            k: ingest[k]
            for k in (
                "archive_name",
                "archive_sha256",
                "files_by_kind",
                "main_layout",
                "legacy_layout",
            )
        },
        "checks": {"passed": int((checks["verdict"] == "PASS").sum()), "total": len(checks)},
        "latest": {
            "active_loans": int(latest_row["active_loans"]),
            "terminated_loans": int(latest_row["terminated_loans"]),
            "current_upb": float(latest_row["current_upb"]),
            "serious_dq_rate": float(latest_row["serious_dq_rate"]),
        },
        "loss_fields": {
            "total_rows": loss.attrs["total_rows"],
            "non_voluntary_exit_rows": loss.attrs["non_voluntary_exit_rows"],
        },
        "min_cell": MIN_CELL,
        "caveats": [
            "Column meanings are inferred from the data, not from Freddie Mac's dictionary; see crt_columns.csv confidence.",
            "Terminated loans stay in every later release as frozen records: use active loans for rates.",
            "Reference pools are selected loans, not the whole book; rates here are not Freddie Mac portfolio rates.",
        ],
        "seconds": round(time.time() - started, 1),
    }
    (OUT / "crt_profile.json").write_text(
        json.dumps(profile, indent=2, default=str), encoding="utf-8"
    )
    logger.info("profile written to %s in %.0fs", OUT, profile["seconds"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
