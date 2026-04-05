"""
model.py — Machine Learning logic for FinSight AI
Trains a Linear Regression model to predict future monthly expenses.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from utils import _find_col, DATE_ALIASES, AMOUNT_ALIASES, CATEGORY_ALIASES, monthly_totals


# ── Data Preparation ──────────────────────────────────────────────────────────
def prepare_ml_data(df: pd.DataFrame) -> pd.DataFrame | None:
    """
    Build a month-level feature table suitable for regression.
    Returns None if the required columns are missing.
    """
    date_col   = _find_col(df, DATE_ALIASES)
    amount_col = _find_col(df, AMOUNT_ALIASES)

    if not date_col or not amount_col:
        return None

    tmp = df.copy()
    tmp[date_col] = pd.to_datetime(tmp[date_col], errors="coerce")
    tmp = tmp.dropna(subset=[date_col])

    # Aggregate to monthly totals
    tmp["_period"] = tmp[date_col].dt.to_period("M")
    monthly = (tmp.groupby("_period")[amount_col]
                  .sum()
                  .reset_index()
                  .rename(columns={"_period": "Period", amount_col: "Total"}))

    if len(monthly) < 3:
        return None  # Not enough data points

    # Ordinal month index as main feature
    monthly = monthly.sort_values("Period").reset_index(drop=True)
    monthly["Month_Num"]   = np.arange(1, len(monthly) + 1)
    monthly["Month_Sin"]   = np.sin(2 * np.pi * monthly["Month_Num"] / 12)
    monthly["Month_Cos"]   = np.cos(2 * np.pi * monthly["Month_Num"] / 12)

    # Lag feature — previous month spend
    monthly["Lag_1"]       = monthly["Total"].shift(1)
    monthly["Rolling_3"]   = monthly["Total"].rolling(3).mean()

    monthly = monthly.dropna().reset_index(drop=True)
    return monthly


# ── Model Training ────────────────────────────────────────────────────────────
FEATURES = ["Month_Num", "Month_Sin", "Month_Cos", "Lag_1", "Rolling_3"]

def train_model(monthly: pd.DataFrame) -> dict:
    """
    Train a Linear Regression model on monthly expense data.
    Returns a dict with model, scaler, metrics, and split data.
    """
    X = monthly[FEATURES].values
    y = monthly["Total"].values

    # Train / test split (80 / 20, no shuffle — preserve time order)
    split = max(1, int(len(X) * 0.8))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Scale features
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test) if len(X_test) else X_test

    # Fit model
    model = LinearRegression()
    model.fit(X_train_s, y_train)

    # Predictions on train set (for display)
    y_train_pred = model.predict(X_train_s)

    # Metrics
    if len(X_test):
        y_test_pred = model.predict(X_test_s)
        mae  = mean_absolute_error(y_test, y_test_pred)
        rmse = mean_squared_error(y_test, y_test_pred) ** 0.5
        r2   = r2_score(y_test, y_test_pred) if len(y_test) > 1 else float("nan")
    else:
        y_test_pred = np.array([])
        mae = rmse = r2 = float("nan")

    return {
        "model":        model,
        "scaler":       scaler,
        "monthly":      monthly,
        "X_train":      X_train,
        "X_test":       X_test,
        "y_train":      y_train,
        "y_test":       y_test,
        "y_train_pred": y_train_pred,
        "y_test_pred":  y_test_pred,
        "split_idx":    split,
        "mae":          mae,
        "rmse":         rmse,
        "r2":           r2,
    }


# ── Future Forecasting ────────────────────────────────────────────────────────
def predict_future(result: dict, n_months: int = 6) -> pd.DataFrame:
    """
    Use the trained model to forecast the next `n_months` of expenses.
    Builds synthetic feature rows by extending the observed sequence.
    """
    model   = result["model"]
    scaler  = result["scaler"]
    monthly = result["monthly"]

    last_idx  = monthly["Month_Num"].max()
    last_val  = monthly["Total"].iloc[-1]
    roll_vals = list(monthly["Total"].tail(2).values)  # keep last 2 for rolling avg

    future_rows = []
    prev_val = last_val

    for i in range(1, n_months + 1):
        m_num = last_idx + i
        roll_vals.append(prev_val)
        rolling_3 = np.mean(roll_vals[-3:]) if len(roll_vals) >= 3 else prev_val

        row = [
            m_num,
            np.sin(2 * np.pi * m_num / 12),
            np.cos(2 * np.pi * m_num / 12),
            prev_val,
            rolling_3,
        ]
        future_rows.append(row)

        # Use predicted value as lag for the next step
        X_scaled = scaler.transform([row])
        pred = model.predict(X_scaled)[0]
        prev_val = pred

    # Build feature array and predict all at once
    X_future = scaler.transform(future_rows)
    preds     = model.predict(X_future)

    # Convert month numbers back to real period labels
    last_period = monthly["Period"].iloc[-1]
    future_periods = [last_period + i for i in range(1, n_months + 1)]

    future_df = pd.DataFrame({
        "Period":          [str(p) for p in future_periods],
        "Predicted_Spend": preds.round(2),
    })
    return future_df


# ── Full pipeline (convenience) ───────────────────────────────────────────────
def run_pipeline(df: pd.DataFrame, n_months: int = 6) -> dict | None:
    """
    End-to-end: prepare → train → forecast.
    Returns None if data is insufficient.
    """
    monthly = prepare_ml_data(df)
    if monthly is None:
        return None

    result  = train_model(monthly)
    future  = predict_future(result, n_months=n_months)
    result["future"] = future
    return result
