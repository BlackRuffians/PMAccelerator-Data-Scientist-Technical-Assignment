"""Exploratory analysis and plots for temperature and precipitation."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from weather_project.io_utils import OUTPUT_DIR


def ensure_output_dir() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR


def plot_temperature_distribution(df: pd.DataFrame) -> Path:
    ensure_output_dir()
    col = "temperature_celsius" if "temperature_celsius" in df.columns else None
    if col is None:
        raise ValueError("temperature_celsius column missing")

    plt.figure(figsize=(8, 4))
    sns.histplot(df[col].dropna(), kde=True, color="steelblue")
    plt.title("Distribution of temperature (°C)")
    plt.xlabel("temperature_celsius")
    plt.tight_layout()
    path = OUTPUT_DIR / "eda_temperature_hist.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_precipitation_distribution(df: pd.DataFrame) -> Path:
    ensure_output_dir()
    col = "precip_mm" if "precip_mm" in df.columns else None
    if col is None:
        raise ValueError("precip_mm column missing")

    # Log1p for skewed rain amounts
    x = df[col].dropna().clip(lower=0)
    plt.figure(figsize=(8, 4))
    sns.histplot(np_log1p_safe(x), kde=True, color="teal")
    plt.title("Distribution of precipitation (log1p mm)")
    plt.xlabel("log1p(precip_mm)")
    plt.tight_layout()
    path = OUTPUT_DIR / "eda_precipitation_hist.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def np_log1p_safe(s: pd.Series) -> pd.Series:
    import numpy as np

    return np.log1p(s.astype(float))


def plot_time_aggregates(df: pd.DataFrame) -> Path:
    """Mean temperature and total precip by calendar day of observation."""
    ensure_output_dir()
    d = df.copy()
    if "precip_mm" not in d.columns and "precip_in" in d.columns:
        d["precip_mm"] = d["precip_in"].astype(float) * 25.4
    d["date"] = d["_ts"].dt.normalize()
    agg = d.groupby("date", as_index=False).agg(
        mean_temp_c=("temperature_celsius", "mean"),
        mean_precip_mm=("precip_mm", "mean"),
    )

    fig, ax1 = plt.subplots(figsize=(10, 4))
    ax1.plot(agg["date"], agg["mean_temp_c"], color="coral", label="Mean temp (°C)")
    ax1.set_ylabel("°C")
    ax2 = ax1.twinx()
    ax2.bar(agg["date"], agg["mean_precip_mm"], alpha=0.25, color="navy", label="Mean precip (mm)")
    ax2.set_ylabel("mm")
    ax1.set_title("Daily aggregates from last_updated (global mean across rows)")
    ax1.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    path = OUTPUT_DIR / "eda_temp_precip_timeseries.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def correlation_heatmap(df: pd.DataFrame, max_cols: int = 12) -> Path:
    ensure_output_dir()
    num = df.select_dtypes(include=["number"]).drop(columns=["last_updated_epoch"], errors="ignore")
    num = num.loc[:, num.std(numeric_only=True) > 0]
    priority = [
        "temperature_celsius",
        "precip_mm",
        "humidity",
        "wind_kph",
        "pressure_mb",
        "temperature_fahrenheit",
    ]
    ordered = [c for c in priority if c in num.columns]
    rest = [c for c in num.columns if c not in ordered]
    cols = (ordered + rest)[:max_cols]
    if len(cols) < 2:
        raise ValueError("Not enough numeric columns for correlation heatmap")

    cm = num[cols].corr()
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=False, cmap="vlag", center=0)
    plt.title("Correlation heatmap (selected numeric features)")
    plt.tight_layout()
    path = OUTPUT_DIR / "eda_correlation_heatmap.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def run_eda(df: pd.DataFrame) -> dict[str, str]:
    paths = {}
    paths["temperature_hist"] = str(plot_temperature_distribution(df))
    paths["precipitation_hist"] = str(plot_precipitation_distribution(df))
    paths["time_series"] = str(plot_time_aggregates(df))
    paths["correlation"] = str(correlation_heatmap(df))
    return paths
