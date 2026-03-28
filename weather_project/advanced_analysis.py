"""Advanced assessment: anomalies, climate, air quality, feature importance, spatial & geo."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.inspection import permutation_importance

from weather_project.io_utils import OUTPUT_DIR


def _ensure_out() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _first_col(df: pd.DataFrame, names: list[str]) -> str | None:
    for n in names:
        if n in df.columns:
            return n
    return None


def resolve_lat_lon(df: pd.DataFrame) -> tuple[str | None, str | None]:
    lat = _first_col(df, ["latitude", "lat", "Latitude"])
    lon = _first_col(df, ["longitude", "lon", "long", "Longitude"])
    return lat, lon


def resolve_air_quality_column(df: pd.DataFrame) -> str | None:
    return _first_col(
        df,
        [
            "air_quality_US-EPA",
            "air_quality_US_EPA",
            "air_quality",
            "pm2_5",
            "PM2.5",
            "pm25",
        ],
    )


def run_anomaly_detection(df: pd.DataFrame, random_state: int = 42) -> dict[str, str]:
    """IsolationForest on core weather numerics; visualize in temp–humidity plane."""
    _ensure_out()
    cols = [
        c
        for c in [
            "temperature_celsius",
            "humidity",
            "wind_kph",
            "pressure_mb",
            "precip_mm",
        ]
        if c in df.columns
    ]
    if len(cols) < 3:
        raise ValueError("Not enough numeric columns for anomaly detection.")

    X = df[cols].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    if len(X) > 20_000:
        X = X.sample(20_000, random_state=random_state)

    iso = IsolationForest(contamination=0.03, random_state=random_state, n_estimators=200)
    iso.fit(X)
    scores = iso.predict(X)
    X = X.copy()
    X["anomaly"] = np.where(scores == -1, "outlier", "inlier")

    summary = X["anomaly"].value_counts().rename_axis("label").reset_index(name="count")
    csv_path = OUTPUT_DIR / "anomaly_detection_summary.csv"
    summary.to_csv(csv_path, index=False)

    plt.figure(figsize=(7, 5))
    if "temperature_celsius" in X.columns and "humidity" in X.columns:
        sns.scatterplot(
            data=X.sample(min(8000, len(X)), random_state=random_state),
            x="temperature_celsius",
            y="humidity",
            hue="anomaly",
            alpha=0.35,
            s=12,
        )
        plt.title("Anomaly detection (IsolationForest) — temp vs humidity")
    else:
        sns.countplot(data=X, x="anomaly")
        plt.title("Anomaly labels")
    plt.tight_layout()
    png = OUTPUT_DIR / "advanced_anomaly_temp_humidity.png"
    plt.savefig(png, dpi=150)
    plt.close()
    return {"summary_csv": str(csv_path), "figure": str(png)}


def run_climate_regional(df: pd.DataFrame) -> dict[str, str]:
    """Long-term pattern: monthly mean temperature by continent."""
    _ensure_out()
    d = df.dropna(subset=["_ts", "temperature_celsius"]).copy()
    d["year_month"] = d["_ts"].dt.to_period("M").dt.to_timestamp()
    g = (
        d.groupby(["year_month", "_continent"], as_index=False)["temperature_celsius"]
        .mean()
        .rename(columns={"temperature_celsius": "mean_temp_c"})
    )
    top_regions = g["_continent"].value_counts().head(6).index.tolist()
    g = g[g["_continent"].isin(top_regions)]
    if g.empty:
        return {"skipped": True}

    plt.figure(figsize=(10, 5))
    for region in top_regions:
        sub = g[g["_continent"] == region]
        plt.plot(sub["year_month"], sub["mean_temp_c"], marker="o", markersize=2, label=region)
    plt.title("Climate-style view: monthly mean °C by region (_continent)")
    plt.xlabel("Month")
    plt.ylabel("Mean temperature (°C)")
    plt.legend(fontsize=8, loc="best")
    plt.xticks(rotation=45)
    plt.tight_layout()
    png = OUTPUT_DIR / "advanced_climate_by_continent.png"
    plt.savefig(png, dpi=150)
    plt.close()
    return {"figure": str(png)}


def run_air_quality_correlations(df: pd.DataFrame) -> dict[str, str] | None:
    air_col = resolve_air_quality_column(df)
    if air_col is None:
        return None

    _ensure_out()
    others = [
        c
        for c in ["temperature_celsius", "humidity", "wind_kph", "pressure_mb", "precip_mm"]
        if c in df.columns
    ]
    use = [air_col] + others
    sub = df[use].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    if len(sub) < 50:
        return None

    cm = sub.corr()
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="RdBu_r", center=0)
    plt.title(f"Air quality vs weather ({air_col})")
    plt.tight_layout()
    heat = OUTPUT_DIR / "advanced_air_quality_correlation.png"
    plt.savefig(heat, dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4))
    sns.scatterplot(data=sub.sample(min(5000, len(sub)), random_state=0), x=air_col, y="humidity", alpha=0.25, s=10)
    plt.title(f"{air_col} vs humidity")
    plt.tight_layout()
    sc = OUTPUT_DIR / "advanced_air_quality_vs_humidity.png"
    plt.savefig(sc, dpi=150)
    plt.close()
    return {"heatmap": str(heat), "scatter": str(sc), "column_used": air_col}


def run_feature_importance(df: pd.DataFrame, random_state: int = 42) -> dict[str, str] | None:
    """RandomForest + permutation importance for same-day temperature prediction."""
    _ensure_out()
    target = "temperature_celsius" if "temperature_celsius" in df.columns else None
    if target is None:
        return None

    drop_substrings = ("lag_", "z_", "_ts", "epoch", "date")
    num = df.select_dtypes(include=["number"])
    feat_cols = []
    for c in num.columns:
        if c == target:
            continue
        if any(s in c for s in drop_substrings):
            continue
        if num[c].std(skipna=True) == 0 or num[c].notna().sum() < 100:
            continue
        feat_cols.append(c)
    feat_cols = feat_cols[:25]
    if len(feat_cols) < 3:
        return None

    sub = df[[target] + feat_cols].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    if len(sub) > 25_000:
        sub = sub.sample(25_000, random_state=random_state)
    X = sub[feat_cols]
    y = sub[target]

    rf = RandomForestRegressor(
        n_estimators=120, max_depth=12, random_state=random_state, n_jobs=-1
    )
    rf.fit(X, y)
    imp = pd.Series(rf.feature_importances_, index=feat_cols).sort_values(ascending=False).head(15)

    plt.figure(figsize=(7, 5))
    imp.iloc[::-1].plot(kind="barh", color="steelblue")
    plt.title("Feature importance (RandomForest, Gini)")
    plt.tight_layout()
    png_rf = OUTPUT_DIR / "advanced_feature_importance_rf.png"
    plt.savefig(png_rf, dpi=150)
    plt.close()

    perm = permutation_importance(rf, X, y, n_repeats=5, random_state=random_state, n_jobs=-1)
    perm_s = pd.Series(perm.importances_mean, index=feat_cols).sort_values(ascending=False).head(15)
    plt.figure(figsize=(7, 5))
    perm_s.iloc[::-1].plot(kind="barh", color="darkorange")
    plt.title("Permutation importance (mean drop in R²)")
    plt.tight_layout()
    png_p = OUTPUT_DIR / "advanced_feature_importance_permutation.png"
    plt.savefig(png_p, dpi=150)
    plt.close()
    return {"rf_figure": str(png_rf), "permutation_figure": str(png_p)}


def run_spatial_map(df: pd.DataFrame) -> dict[str, str] | None:
    lat_c, lon_c = resolve_lat_lon(df)
    if not lat_c or not lon_c or "temperature_celsius" not in df.columns:
        return None
    _ensure_out()
    sub = df[[lat_c, lon_c, "temperature_celsius"]].astype(float).dropna()
    if len(sub) < 30:
        return None
    if len(sub) > 25_000:
        sub = sub.sample(25_000, random_state=0)

    plt.figure(figsize=(8, 5))
    plt.hexbin(
        sub[lon_c],
        sub[lat_c],
        C=sub["temperature_celsius"],
        reduce_C_function=np.mean,
        gridsize=40,
        cmap="coolwarm",
        mincnt=1,
    )
    plt.colorbar(label="Mean °C")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("Spatial pattern: mean temperature by location bin")
    plt.tight_layout()
    png = OUTPUT_DIR / "advanced_spatial_temp_hexbin.png"
    plt.savefig(png, dpi=150)
    plt.close()
    return {"figure": str(png)}


def run_geographic_comparison(df: pd.DataFrame) -> dict[str, str] | None:
    if "country" not in df.columns or "temperature_celsius" not in df.columns:
        return None
    _ensure_out()
    d = df[["country", "temperature_celsius"]].dropna()
    counts = d["country"].value_counts()
    keep = counts.head(18).index
    d = d[d["country"].isin(keep)]

    plt.figure(figsize=(9, 5))
    order = (
        d.groupby("country")["temperature_celsius"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    sns.boxplot(data=d, x="country", y="temperature_celsius", order=order, fliersize=1)
    plt.xticks(rotation=60, ha="right")
    plt.title("Temperature distribution by country (top 18 by row count)")
    plt.tight_layout()
    png = OUTPUT_DIR / "advanced_geo_temp_by_country.png"
    plt.savefig(png, dpi=150)
    plt.close()
    return {"figure": str(png)}


def run_advanced_pipeline(df: pd.DataFrame) -> dict[str, object]:
    """Runs all advanced analyses; skips sections when columns are missing."""
    out: dict[str, object] = {}
    out["anomaly"] = run_anomaly_detection(df)

    out["climate"] = run_climate_regional(df)

    aq = run_air_quality_correlations(df)
    out["air_quality"] = aq if aq else {"skipped": "no air-quality column found"}

    fi = run_feature_importance(df)
    out["feature_importance"] = fi if fi else {"skipped": "insufficient numeric features"}

    sp = run_spatial_map(df)
    out["spatial"] = sp if sp else {"skipped": "latitude/longitude not available"}

    geo = run_geographic_comparison(df)
    out["geographic"] = geo if geo else {"skipped": "country column not available"}
    return out
