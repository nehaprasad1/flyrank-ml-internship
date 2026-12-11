"""Shared helpers for the Refresh / Content Opportunity Scoring capstone.

One place for the data contract (ML-04), the frozen rule baseline (ML-07) and the metric, so
every notebook builds exactly the same frame.

Decision moment: the end of day 15 of month M.
    features  <- days 1-15 of M, the second half of M-1, and static page/client context
    label     <- days 16..end of M only (declining_with_demand)
Population: pages with >= 100 Search Console impressions in days 1-15 of M.

Caches (work/outputs/cache/*.parquet) are gitignored: data never enters the repo.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

REL = "hf://datasets/FlyRank/internship-warehouse"
MIN_IMPRESSIONS = 100
SEED = 42

# Model inputs - every one is knowable at the decision moment (see FEATURE_NOTES).
NUMERIC_FEATURES = [
    "log_imp_d1_15", "ctr_d1_15", "position_d1_15", "days_active_d1_15", "momentum_d1_15",
    "ctr_gap", "peak_day_share_d1_15", "trend_vs_prev_half", "client_momentum_d1_15",
    "content_age_days",
]
CATEGORICAL_FEATURES = ["content_type", "main_intent"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_NOTES = {
    "log_imp_d1_15": "log of impressions, days 1-15 (already happened)",
    "ctr_d1_15": "clicks / impressions x100, days 1-15",
    "position_d1_15": "impression-weighted position, days 1-15 (rows with a recorded position)",
    "days_active_d1_15": "days of 15 with >= 1 impression",
    "momentum_d1_15": "log(impr days 9-15) - log(impr days 1-7)",
    "ctr_gap": "CTR minus the median CTR of pages in the same position tier, same month, days 1-15",
    "peak_day_share_d1_15": "best single day / all impressions, days 1-15 (spikiness)",
    "trend_vs_prev_half": "log daily impr days 1-15 minus log daily impr in the second half of the previous month",
    "client_momentum_d1_15": "the whole client's momentum (all its pages), days 9-15 vs 1-7 - a sitewide context, not an ID",
    "content_age_days": "decision date - content_created_date (creation dates do not change later)",
    "content_type": "page type from dim_content (static)",
    "main_intent": "keyword intent from dim_content (static)",
}

# Never inputs: label sources, future windows, IDs, snapshot fields that can change after the decision.
NEVER_FEATURES = [
    "imp_late", "declining_with_demand",                       # label window / label
    "client_hash_id", "content_hash_id",                       # IDs: grouping only
    "content_updated_date", "last_optimized_date", "word_count", "char_count",  # July-2026 snapshot, can hold future edits
    "ga4_*", "fact_content_query_90d.*",                       # GA4 coverage ~4%; query table window overlaps Apr-Jun
]


# --------------------------------------------------------------------------------------------
# connection

def resolve_token() -> str:
    """env var -> Colab Secret -> local `hf auth login` -> prompt. Never printed."""
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        try:
            from google.colab import userdata  # type: ignore
            tok = userdata.get("HF_TOKEN")
        except Exception:
            pass
    if not tok:
        try:
            from huggingface_hub import get_token
            tok = get_token()
        except Exception:
            pass
    if not tok:
        import getpass
        tok = getpass.getpass("Hugging Face READ token: ")
    return tok


def connect():
    import duckdb
    con = duckdb.connect()
    try:
        con.execute("SET enable_progress_bar = false")
    except duckdb.Error:
        pass
    con.execute(f"CREATE OR REPLACE SECRET hf (TYPE huggingface, TOKEN '{resolve_token()}')")
    return con


def repo_root() -> Path:
    here = Path.cwd()
    for p in [here, *here.parents]:
        if (p / "work").is_dir() and (p / "skills").is_dir():
            return p
    return here


def cache_dir() -> Path:
    d = repo_root() / "work" / "outputs" / "cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------------------------------
# raw aggregates (one download per month, cached)

_CON = None


def _lazy(con):
    """Connect to Hugging Face only when a cache file is missing."""
    global _CON
    if con is not None:
        return con
    if _CON is None:
        _CON = connect()
    return _CON


def month_halves(con, month: str) -> pd.DataFrame:
    """Per page: days 1-15 aggregates and days 16-end impressions for one month partition."""
    path = cache_dir() / f"halves_{month}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    con = _lazy(con)
    first = f"DATE '{month}-15'"
    df = con.execute(f"""
        SELECT client_hash_id, content_hash_id,
            SUM(gsc_impressions)  FILTER (WHERE report_date <= {first})                          AS imp_d1_15,
            SUM(gsc_clicks)       FILTER (WHERE report_date <= {first})                          AS clk_d1_15,
            SUM(gsc_sum_position) FILTER (WHERE report_date <= {first} AND gsc_sum_position > 0) AS sumpos_d1_15,
            SUM(gsc_impressions)  FILTER (WHERE report_date <= {first} AND gsc_sum_position > 0) AS imp_with_pos_d1_15,
            COUNT(*)              FILTER (WHERE report_date <= {first})                          AS days_active_d1_15,
            MAX(gsc_impressions)  FILTER (WHERE report_date <= {first})                          AS peak_day_imp_d1_15,
            SUM(gsc_impressions)  FILTER (WHERE day(report_date) BETWEEN 1 AND 7)                AS imp_d1_7,
            SUM(gsc_impressions)  FILTER (WHERE day(report_date) BETWEEN 9 AND 15)               AS imp_d9_15,
            SUM(gsc_impressions)  FILTER (WHERE report_date > {first})                           AS imp_late,
            COUNT(DISTINCT report_date) FILTER (WHERE report_date > {first})                     AS late_days_seen,
            MAX(report_date)                                                                      AS last_date_seen
        FROM read_parquet('{REL}/fact_content_daily_performance/month={month}/*.parquet')
        WHERE gsc_data_available IS TRUE
        GROUP BY client_hash_id, content_hash_id
    """).df()
    num = [c for c in df.columns if c not in ("client_hash_id", "content_hash_id", "last_date_seen")]
    df[num] = df[num].fillna(0)
    df.to_parquet(path, index=False)
    return df


def dim_content(con) -> pd.DataFrame:
    path = cache_dir() / "dim_content_static.parquet"
    if path.exists():
        return pd.read_parquet(path)
    con = _lazy(con)
    df = con.execute(f"""
        SELECT content_hash_id, content_type, main_intent, content_created_date
        FROM read_parquet('{REL}/dim_content.parquet')
    """).df()
    df.to_parquet(path, index=False)
    return df


def prev_month(month: str) -> str:
    p = pd.Period(month, "M") - 1
    return str(p)


# --------------------------------------------------------------------------------------------
# the frame

def build_frame(month: str, con=None) -> pd.DataFrame:
    """One row per page with >= 100 impressions in days 1-15 of `month`. Features + label."""
    cur = month_halves(con, month)
    prev = month_halves(con, prev_month(month))[["content_hash_id", "imp_late"]].rename(
        columns={"imp_late": "imp_prev_late"})
    dims = dim_content(con)

    f = cur[cur["imp_d1_15"] >= MIN_IMPRESSIONS].copy()
    f["month"] = month
    decision = pd.Timestamp(f"{month}-15")
    n_late_days = pd.Period(month, "M").days_in_month - 15
    n_prev_late = pd.Period(prev_month(month), "M").days_in_month - 15

    # features (days 1-15 and earlier only)
    f["log_imp_d1_15"] = np.log1p(f["imp_d1_15"])
    f["ctr_d1_15"] = f["clk_d1_15"] / f["imp_d1_15"] * 100
    f["position_d1_15"] = f["sumpos_d1_15"] / f["imp_with_pos_d1_15"].replace(0, np.nan)
    f["momentum_d1_15"] = np.log1p(f["imp_d9_15"]) - np.log1p(f["imp_d1_7"])
    f["peak_day_share_d1_15"] = f["peak_day_imp_d1_15"] / f["imp_d1_15"]
    f["position_tier"] = pd.cut(f["position_d1_15"], [0, 3, 10, 20, 50, np.inf],
                                labels=["top_3", "page_1", "striking", "page_3_5", "deep"])
    f["expected_ctr"] = f.groupby("position_tier", observed=True)["ctr_d1_15"].transform("median")
    f["ctr_gap"] = f["ctr_d1_15"] - f["expected_ctr"]

    f = f.merge(prev, on="content_hash_id", how="left")
    f["imp_prev_late"] = f["imp_prev_late"].fillna(0)
    f["trend_vs_prev_half"] = np.log1p(f["imp_d1_15"] / 15) - np.log1p(f["imp_prev_late"] / n_prev_late)

    # sitewide context: the client's own momentum over ALL its pages (no ID enters the model)
    cl = cur.groupby("client_hash_id")[["imp_d1_7", "imp_d9_15"]].sum()
    cl["client_momentum_d1_15"] = np.log1p(cl["imp_d9_15"]) - np.log1p(cl["imp_d1_7"])
    f = f.merge(cl[["client_momentum_d1_15"]], left_on="client_hash_id", right_index=True, how="left")

    f = f.merge(dims, on="content_hash_id", how="left")
    created = pd.to_datetime(f["content_created_date"])
    f["content_age_days"] = (decision - created).dt.days
    f.loc[f["content_age_days"] < 0, "content_age_days"] = np.nan    # created after the decision: unknown
    for c in CATEGORICAL_FEATURES:
        f[c] = f[c].fillna("unknown").astype(str)

    # label (days 16..end only) - evaluation, never an input
    f["declining_with_demand"] = ((f["imp_late"] / n_late_days) < 0.8 * (f["imp_d1_15"] / 15)).astype(int)
    return f.reset_index(drop=True)


# --------------------------------------------------------------------------------------------
# frozen ML-07 rule baseline

def add_baseline(f: pd.DataFrame) -> pd.DataFrame:
    f = f.copy()
    f["drop_size"] = np.clip(-f["momentum_d1_15"], 0, None)
    f["ctr_below"] = f["ctr_gap"] < 0
    f["collapsed"] = f["imp_d9_15"] < 0.10 * f["imp_d1_7"]
    f["baseline_score"] = f["drop_size"] * np.where(f["ctr_below"], 2, 1)
    sliding = f["drop_size"] > 0
    f["reason_code"] = np.select(
        [f["collapsed"], sliding & f["ctr_below"], sliding, f["ctr_below"]],
        ["impressions_collapsed", "sliding_and_low_ctr", "sliding_impressions", "low_ctr_for_position"],
        default="no_flag")
    f["action"] = f["reason_code"].map({
        "impressions_collapsed": "check_indexing", "sliding_and_low_ctr": "refresh_content_and_snippet",
        "sliding_impressions": "refresh_content", "low_ctr_for_position": "rewrite_title_meta",
        "no_flag": "monitor"})
    return f


# --------------------------------------------------------------------------------------------
# metric

def precision_at_k(scores, labels, k, tiebreak=None) -> float:
    """Share of true positives among the k highest scores (ties broken by `tiebreak`, then order)."""
    d = pd.DataFrame({"s": np.asarray(scores, dtype=float), "y": np.asarray(labels)})
    d["t"] = 0.0 if tiebreak is None else np.asarray(tiebreak, dtype=float)
    d = d.sort_values(["s", "t"], ascending=False, kind="stable")
    return float(d["y"].head(int(k)).mean())


def top10_k(n: int) -> int:
    return max(1, int(n * 0.10))


def heldout_split(frame: pd.DataFrame, seed: int = SEED):
    """The ML-04/ML-07 client-grouped split: 25% of clients held out."""
    from sklearn.model_selection import GroupShuffleSplit
    return next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
                .split(frame, groups=frame["client_hash_id"]))
