"""
Weather trend forecasting — PM Accelerator technical assessment.

Implements Basic + Advanced tracks: cleaning/EDA, baseline Ridge forecast,
anomaly detection, multi-model ensemble, climate/air/spatial/geo analyses,
and feature importance.

Run from project root after placing the Kaggle CSV in data/:

    python -m venv .venv
    .venv\\Scripts\\activate
    pip install -r requirements.txt
    python main.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import json

import numpy as np

from weather_project.advanced_analysis import run_advanced_pipeline
from weather_project.cleaning import clean_pipeline
from weather_project.eda import run_eda
from weather_project.ensemble_forecast import run_ensemble_comparison
from weather_project.forecast import prepare_lagged_daily, train_forecast_model
from weather_project.io_utils import OUTPUT_DIR, load_raw


def main() -> None:
    print("Loading data...")
    raw = load_raw()
    print(f"Rows: {len(raw):,}, columns: {len(raw.columns)}")

    print("Cleaning and preprocessing...")
    clean = clean_pipeline(raw)
    print(f"Rows after valid timestamps: {len(clean):,}")

    print("EDA (basic, saving figures to outputs/)...")
    eda_paths = run_eda(clean)
    for k, v in eda_paths.items():
        print(f"  {k}: {v}")

    print("Baseline forecasting (Ridge on lags, last_updated-based daily series)...")
    baseline = train_forecast_model(clean, target_col="temperature_celsius", test_ratio=0.2)
    print("  Train:", baseline["train_metrics"])
    print("  Test:", baseline["test_metrics"])

    daily, _ = prepare_lagged_daily(clean, target_col="temperature_celsius")
    if len(daily) >= 35:
        print("Advanced: multi-model comparison + ensemble...")
        ensemble = run_ensemble_comparison(clean, target_col="temperature_celsius", test_ratio=0.2)
        print("  Best test MAE model:", ensemble["best_test_mae_model"])
        print("  Ensemble (mean) test:", ensemble["ensemble_mean_test_metrics"])
        print("  Ensemble (val-weighted) test:", ensemble["ensemble_weighted_test_metrics"])
        print("  Weights (from tail val MAE):", ensemble["ensemble_weights"])
    else:
        ensemble = {"skipped": f"only {len(daily)} lagged days (need ~35+ for ensemble)."}
        print("Skipping ensemble:", ensemble["skipped"])

    print("Advanced: anomalies, climate, air quality, feature importance, spatial, geographic...")
    advanced = run_advanced_pipeline(clean)
    for section, payload in advanced.items():
        print(f"  {section}:", payload)

    summary = {
        "eda_outputs": eda_paths,
        "baseline_forecast_train": baseline["train_metrics"],
        "baseline_forecast_test": baseline["test_metrics"],
        "n_train_days": baseline["n_train_days"],
        "n_test_days": baseline["n_test_days"],
        "ensemble": ensemble,
        "advanced": advanced,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUTPUT_DIR / "run_summary.json"

    def _json_default(o: object) -> object:
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=_json_default)
    print("Wrote", out_json)


if __name__ == "__main__":
    main()
