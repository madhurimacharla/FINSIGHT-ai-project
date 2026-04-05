"""
utils.py — Data processing utilities for FinSight AI
Handles loading, cleaning, and transforming financial data.
"""

import pandas as pd
import numpy as np
from io import StringIO


# ── Column name aliases ──────────────────────────────────────────────────────
DATE_ALIASES   = ["date", "transaction_date", "trans_date", "day", "period"]
AMOUNT_ALIASES = ["amount", "expense", "cost", "value", "price", "total", "debit", "credit"]
CATEGORY_ALIASES = ["category", "type", "group", "label", "tag", "description"]


def _find_col(df: pd.DataFrame, aliases: list[str]) -> str | None:
    """Return the first column name that matches any alias (case-insensitive)."""
    lower_map = {c.lower(): c for c in df.columns}
    for alias in aliases:
        if alias in lower_map:
            return lower_map[alias]
    return None


# ── Loading ──────────────────────────────────────────────────────────────────
def load_csv(uploaded_file) -> pd.DataFrame:
    """Read an uploaded Streamlit file object into a DataFrame."""
    content = uploaded_file.read().decode("utf-8", errors="replace")
    df = pd.read_csv(StringIO(content))
    df.columns = df.columns.str.strip()          # strip whitespace from headers
    return df


def load_sample_data() -> pd.DataFrame:
    """Generate a realistic 12-month sample dataset for demo purposes."""
    np.random.seed(42)
    months = pd.date_range("2024-01-01", periods=12, freq="MS")
    categories = ["Housing", "Food", "Transport", "Entertainment",
                  "Healthcare", "Utilities", "Shopping", "Savings"]

    records = []
    for month in months:
        for cat in categories:
            base = {
                "Housing": 18000, "Food": 8000, "Transport": 4000,
                "Entertainment": 3000, "Healthcare": 2500, "Utilities": 2000,
                "Shopping": 5000, "Savings": 6000,
            }[cat]
            noise = np.random.normal(0, base * 0.1)
            records.append({
                "date": month.strftime("%Y-%m-%d"),
                "category": cat,
                "amount": max(500, round(base + noise, 2)),
                "income": 55000 + np.random.normal(0, 2000),
            })

    df = pd.DataFrame(records)
    # Randomly introduce a few missing values to showcase cleaning
    idx = np.random.choice(df.index, size=5, replace=False)
    df.loc[idx, "amount"] = np.nan
    return df


# ── Cleaning ─────────────────────────────────────────────────────────────────
def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Perform standard data-cleaning steps.
    Returns (cleaned_df, report_dict).
    """
    report = {}
    original_rows = len(df)

    # 1. Detect & parse date column
    date_col = _find_col(df, DATE_ALIASES)
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        report["date_col"] = date_col

    # 2. Detect amount column
    amt_col = _find_col(df, AMOUNT_ALIASES)
    if amt_col:
        df[amt_col] = pd.to_numeric(df[amt_col], errors="coerce")
        report["amount_col"] = amt_col

    # 3. Handle missing values
    missing_before = df.isnull().sum().sum()
    if amt_col and df[amt_col].isnull().any():
        # Fill numeric NaN with column median (robust to outliers)
        df[amt_col] = df[amt_col].fillna(df[amt_col].median())

    # Fill remaining numeric columns
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # Fill categorical columns with mode
    cat_cols = df.select_dtypes(include=["object"]).columns
    for c in cat_cols:
        if df[c].isnull().any():
            df[c] = df[c].fillna(df[c].mode().iloc[0])

    missing_after = df.isnull().sum().sum()
    report["missing_filled"] = int(missing_before - missing_after)

    # 4. Remove fully duplicate rows
    dupes = df.duplicated().sum()
    df = df.drop_duplicates().reset_index(drop=True)
    report["duplicates_removed"] = int(dupes)
    report["rows_after"] = len(df)
    report["rows_before"] = original_rows

    return df, report


# ── Feature Engineering ──────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add time-based features used by the ML model."""
    date_col = _find_col(df, DATE_ALIASES)
    if date_col and pd.api.types.is_datetime64_any_dtype(df[date_col]):
        df = df.copy()
        df["month"]      = df[date_col].dt.month
        df["year"]       = df[date_col].dt.year
        df["month_num"]  = (df["year"] - df["year"].min()) * 12 + df["month"]
        df["quarter"]    = df[date_col].dt.quarter
        df["day_of_week"]= df[date_col].dt.dayofweek
    return df


# ── Aggregation helpers ──────────────────────────────────────────────────────
def monthly_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate expenses by month for trend analysis."""
    date_col   = _find_col(df, DATE_ALIASES)
    amount_col = _find_col(df, AMOUNT_ALIASES)
    if not date_col or not amount_col:
        return pd.DataFrame()

    tmp = df.copy()
    tmp["_ym"] = pd.to_datetime(tmp[date_col]).dt.to_period("M")
    agg = (tmp.groupby("_ym")[amount_col]
              .sum()
              .reset_index()
              .rename(columns={"_ym": "Month", amount_col: "Total"}))
    agg["Month"] = agg["Month"].astype(str)
    return agg


def category_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate expenses by category."""
    cat_col    = _find_col(df, CATEGORY_ALIASES)
    amount_col = _find_col(df, AMOUNT_ALIASES)
    if not cat_col or not amount_col:
        return pd.DataFrame()

    agg = (df.groupby(cat_col)[amount_col]
             .sum()
             .reset_index()
             .rename(columns={cat_col: "Category", amount_col: "Total"})
             .sort_values("Total", ascending=False))
    return agg


# ── Anomaly detection ────────────────────────────────────────────────────────
def detect_anomalies(df: pd.DataFrame, z_thresh: float = 2.5) -> pd.DataFrame:
    """
    Flag rows where the amount deviates by more than `z_thresh` standard
    deviations from the mean.  Returns only the anomalous rows.
    """
    amount_col = _find_col(df, AMOUNT_ALIASES)
    if not amount_col:
        return pd.DataFrame()

    amounts = df[amount_col].dropna()
    mean, std = amounts.mean(), amounts.std()
    if std == 0:
        return pd.DataFrame()

    z_scores = (df[amount_col] - mean) / std
    anomalies = df[z_scores.abs() > z_thresh].copy()
    anomalies["Z-Score"] = z_scores[z_scores.abs() > z_thresh].round(2)
    return anomalies


# ── Savings insights ─────────────────────────────────────────────────────────
def generate_insights(df: pd.DataFrame) -> list[str]:
    """Return a list of plain-English financial insight strings."""
    insights = []
    amount_col = _find_col(df, AMOUNT_ALIASES)
    cat_col    = _find_col(df, CATEGORY_ALIASES)

    if not amount_col:
        return ["Could not detect an amount column for insights."]

    total  = df[amount_col].sum()
    mean   = df[amount_col].mean()
    median = df[amount_col].median()

    insights.append(f"📊 Total expenditure in dataset: ₹{total:,.0f}")
    insights.append(f"📈 Average transaction amount: ₹{mean:,.0f}")

    if mean > median * 1.3:
        insights.append("⚠️ High-value outliers are inflating your average — review large transactions.")

    if cat_col:
        cat_agg = category_totals(df)
        if not cat_agg.empty:
            top = cat_agg.iloc[0]
            pct = top["Total"] / total * 100
            insights.append(f"💸 Highest spend category: **{top['Category']}** ({pct:.1f}% of total).")
            if pct > 40:
                insights.append(f"🔴 {top['Category']} exceeds 40% of total spend — consider reviewing this category.")

            # Savings ratio (if savings category exists)
            sav = cat_agg[cat_agg["Category"].str.lower() == "savings"]
            if not sav.empty:
                sav_pct = sav["Total"].values[0] / total * 100
                if sav_pct < 20:
                    insights.append(f"💡 Savings are only {sav_pct:.1f}% of total — aim for at least 20%.")
                else:
                    insights.append(f"✅ Savings rate is healthy at {sav_pct:.1f}%.")

    anomalies = detect_anomalies(df)
    if not anomalies.empty:
        insights.append(f"🚨 {len(anomalies)} anomalous transaction(s) detected — possible errors or one-off events.")

    return insights


# ── CSV export ────────────────────────────────────────────────────────────────
def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to CSV bytes for Streamlit download."""
    return df.to_csv(index=False).encode("utf-8")
