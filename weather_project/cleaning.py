"""Data cleaning: missing values, outliers, normalization."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from weather_project.geo_continent import continent_for_country


def resolve_time_column(df: pd.DataFrame) -> str:
    """Pick the observation timestamp column required by the assessment."""
    candidates = [
        "last_updated",
        "lastupdated",
        "Last_Updated",
        "last_updated_epoch",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(
        "Could not find a time column (expected last_updated or similar). "
        f"Columns: {list(df.columns)[:30]}..."
    )


def parse_time_series(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    out = df.copy()
    if time_col == "last_updated_epoch":
        out["_ts"] = pd.to_datetime(out[time_col], unit="s", errors="coerce")
    else:
        out["_ts"] = pd.to_datetime(out[time_col], errors="coerce", utc=True)
        if getattr(out["_ts"].dt, "tz", None) is not None:
            out["_ts"] = out["_ts"].dt.tz_convert(None)
    return out


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include=[np.number]).columns.tolist()


def impute_missing(df: pd.DataFrame, exclude: list[str] | None = None) -> pd.DataFrame:
    """Median imputation for numeric columns; mode for low-cardinality object columns."""
    exclude = set(exclude or [])
    out = df.copy()
    num_cols = [c for c in numeric_columns(out) if c not in exclude]
    for c in num_cols:
        med = out[c].median()
        if pd.isna(med):
            out[c] = out[c].fillna(0.0)
        else:
            out[c] = out[c].fillna(med)

    obj_cols = out.select_dtypes(include=["object"]).columns
    for c in obj_cols:
        if c in exclude:
            continue
        if out[c].nunique(dropna=True) <= 200:
            mode = out[c].mode(dropna=True)
            fill = mode.iloc[0] if len(mode) else "unknown"
            out[c] = out[c].fillna(fill)
    return out


def clip_outliers_iqr(df: pd.DataFrame, columns: list[str], k: float = 1.5) -> pd.DataFrame:
    """Winsorize numeric columns using IQR fences (keeps all rows)."""
    out = df.copy()
    for c in columns:
        if c not in out.columns:
            continue
        s = out[c]
        if not pd.api.types.is_numeric_dtype(s):
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - k * iqr, q3 + k * iqr
        out[c] = s.clip(lower=low, upper=high)
    return out


def add_normalized_features(
    df: pd.DataFrame, columns: list[str], prefix: str = "z_"
) -> tuple[pd.DataFrame, StandardScaler, list[str]]:
    """Append z-scored copies of selected numeric columns."""
    out = df.copy()
    use = [c for c in columns if c in out.columns and pd.api.types.is_numeric_dtype(out[c])]
    if not use:
        return out, StandardScaler(), []
    scaler = StandardScaler()
    z = scaler.fit_transform(out[use].astype(float))
    for i, c in enumerate(use):
        out[f"{prefix}{c}"] = z[:, i]
    return out, scaler, use


def clean_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full cleaning pass: parse time, drop rows with invalid timestamps,
    impute, winsorize key weather numerics, add z-scores for modelling features.
    """
    time_col = resolve_time_column(df)
    df = parse_time_series(df, time_col)
    df = df.dropna(subset=["_ts"])

    key_numeric = [
        "temperature_celsius",
        "temperature_fahrenheit",
        "precip_mm",
        "precip_in",
        "humidity",
        "wind_kph",
        "pressure_mb",
    ]
    present = [c for c in key_numeric if c in df.columns]
    for extra in ("air_quality", "pm2_5", "air_quality_US-EPA", "air_quality_US_EPA"):
        if extra in df.columns and extra not in present:
            present.append(extra)
    df = impute_missing(df, exclude=["_ts"])
    df = clip_outliers_iqr(df, present)

    z_cols = [c for c in present if c not in ("precip_in",)]  # avoid duplicate scale with mm
    df, _, _ = add_normalized_features(df, z_cols)
    df = add_continent_column(df)
    return df


def add_continent_column(df: pd.DataFrame) -> pd.DataFrame:
    """Region label for climate / geographic analyses (Advanced track)."""
    out = df.copy()
    if "_continent" in out.columns:
        return out
    if "continent" in out.columns:
        out["_continent"] = out["continent"].astype(str)
        return out
    if "country" in out.columns:
        out["_continent"] = out["country"].map(continent_for_country)
    else:
        out["_continent"] = "Unknown"
    return out
