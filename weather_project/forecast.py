"""Time-series forecasting using last_updated-based daily aggregates."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from weather_project.io_utils import OUTPUT_DIR


def build_daily_series(df: pd.DataFrame, value_col: str = "temperature_celsius") -> pd.DataFrame:
    """One row per calendar day: mean of value_col across all locations/rows that day."""
    d = df.copy()
    d["date"] = d["_ts"].dt.normalize()
    series = d.groupby("date", as_index=False)[value_col].mean().sort_values("date")
    series = series.rename(columns={value_col: "y"})
    return series.reset_index(drop=True)


def add_lags(s: pd.DataFrame, lags: tuple[int, ...] = (1, 2, 3, 7)) -> pd.DataFrame:
    out = s.copy()
    for L in lags:
        out[f"lag_{L}"] = out["y"].shift(L)
    return out


def prepare_lagged_daily(
    df: pd.DataFrame,
    target_col: str = "temperature_celsius",
    lags: tuple[int, ...] = (1, 2, 3, 7),
) -> tuple[pd.DataFrame, list[str]]:
    """Daily mean target with lag features; rows with NaN lags dropped."""
    daily = build_daily_series(df, value_col=target_col)
    daily = add_lags(daily, lags=lags)
    daily = daily.dropna().reset_index(drop=True)
    feature_cols = [c for c in daily.columns if c.startswith("lag_")]
    return daily, feature_cols


def time_series_split(df: pd.DataFrame, test_ratio: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = len(df)
    cut = int(n * (1 - test_ratio))
    cut = max(cut, 10)
    train, test = df.iloc[:cut], df.iloc[cut:]
    if len(test) == 0:
        raise ValueError("Test set empty; increase data or lower test_ratio.")
    return train, test


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    # sMAPE works when targets cross zero (unlike MAPE in °C).
    smape = float(
        np.mean(2.0 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + 1e-6)) * 100.0
    )
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "sMAPE_pct": smape}


def train_forecast_model(
    df: pd.DataFrame,
    target_col: str = "temperature_celsius",
    test_ratio: float = 0.2,
) -> dict:
    """
    Ridge regression on lagged daily means. Simple, stable baseline for assessment.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    daily, feature_cols = prepare_lagged_daily(df, target_col=target_col)
    train, test = time_series_split(daily, test_ratio=test_ratio)

    X_train, y_train = train[feature_cols], train["y"]
    X_test, y_test = test[feature_cols], test["y"]

    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)

    train_m = metrics(y_train.to_numpy(), pred_train)
    test_m = metrics(y_test.to_numpy(), pred_test)

    # Plot test period
    plt.figure(figsize=(10, 4))
    plt.plot(test["date"], y_test, label="Actual", color="black")
    plt.plot(test["date"], pred_test, label="Predicted", color="darkorange")
    plt.title("Forecast vs actual (test window, daily mean temperature)")
    plt.xlabel("Date")
    plt.ylabel("°C")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    fig_path = OUTPUT_DIR / "forecast_test_fit.png"
    plt.savefig(fig_path, dpi=150)
    plt.close()

    report = pd.DataFrame([{"split": "train", **train_m}, {"split": "test", **test_m}])
    csv_path = OUTPUT_DIR / "forecast_metrics.csv"
    report.to_csv(csv_path, index=False)

    return {
        "model": model,
        "feature_cols": feature_cols,
        "train_metrics": train_m,
        "test_metrics": test_m,
        "figure": str(fig_path),
        "metrics_csv": str(csv_path),
        "n_train_days": len(train),
        "n_test_days": len(test),
    }
