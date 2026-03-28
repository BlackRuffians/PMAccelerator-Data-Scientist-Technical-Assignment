"""Compare several forecasters; mean ensemble + validation-weighted ensemble."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error

from weather_project.forecast import metrics, prepare_lagged_daily, time_series_split
from weather_project.io_utils import OUTPUT_DIR


def _make_models() -> dict[str, object]:
    return {
        "ridge": Ridge(alpha=1.0),
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=120, max_depth=10, random_state=42, n_jobs=-1
        ),
        "gradient_boosting": GradientBoostingRegressor(
            random_state=42, max_depth=3, learning_rate=0.08, n_estimators=120
        ),
    }


def _tail_validation_split(train: pd.DataFrame, val_ratio: float = 0.15) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Last chunk of the training period = validation (no shuffling)."""
    n_val = max(3, int(len(train) * val_ratio))
    n_val = min(n_val, len(train) - 5)
    if n_val < 1 or len(train) - n_val < 5:
        n_val = max(1, len(train) // 5)
    cut = len(train) - n_val
    return train.iloc[:cut], train.iloc[cut:]


def _inverse_mae_weights(val_maes: dict[str, float]) -> dict[str, float]:
    eps = 1e-6
    raw = np.array([1.0 / (val_maes[k] + eps) for k in sorted(val_maes.keys())])
    names = sorted(val_maes.keys())
    s = raw.sum()
    return {names[i]: float(raw[i] / s) for i in range(len(names))}


def run_ensemble_comparison(
    df: pd.DataFrame,
    target_col: str = "temperature_celsius",
    test_ratio: float = 0.2,
    val_ratio: float = 0.15,
) -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    daily, feature_cols = prepare_lagged_daily(df, target_col=target_col)
    train, test = time_series_split(daily, test_ratio=test_ratio)
    X_train, y_train = train[feature_cols], train["y"].to_numpy()
    X_test, y_test = test[feature_cols], test["y"].to_numpy()

    train_fit, train_val = _tail_validation_split(train, val_ratio=val_ratio)
    X_fit = train_fit[feature_cols]
    y_fit = train_fit["y"].to_numpy()
    X_val = train_val[feature_cols]
    y_val = train_val["y"].to_numpy()

    val_maes: dict[str, float] = {}
    for name, model in _make_models().items():
        model.fit(X_fit, y_fit)
        val_maes[name] = float(mean_absolute_error(y_val, model.predict(X_val)))
    weights = _inverse_mae_weights(val_maes)

    models = _make_models()
    test_preds: dict[str, np.ndarray] = {}
    train_preds: dict[str, np.ndarray] = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        train_preds[name] = model.predict(X_train)
        test_preds[name] = model.predict(X_test)

    order = list(test_preds.keys())
    stack = np.column_stack([test_preds[k] for k in order])
    w_vec = np.array([weights[k] for k in order])
    ensemble_mean_test = stack.mean(axis=1)
    ensemble_weighted_test = stack @ w_vec

    stack_tr = np.column_stack([train_preds[k] for k in order])
    ensemble_mean_train = stack_tr.mean(axis=1)
    ensemble_weighted_train = stack_tr @ w_vec

    rows = []
    for name in order:
        rows.append({"model": name, "split": "train", **metrics(y_train, train_preds[name])})
        rows.append({"model": name, "split": "test", **metrics(y_test, test_preds[name])})
    rows.append({"model": "ensemble_mean", "split": "train", **metrics(y_train, ensemble_mean_train)})
    rows.append({"model": "ensemble_mean", "split": "test", **metrics(y_test, ensemble_mean_test)})
    rows.append(
        {"model": "ensemble_weighted_val", "split": "train", **metrics(y_train, ensemble_weighted_train)}
    )
    rows.append(
        {"model": "ensemble_weighted_val", "split": "test", **metrics(y_test, ensemble_weighted_test)}
    )
    report = pd.DataFrame(rows)
    csv_path = OUTPUT_DIR / "forecast_model_comparison.csv"
    report.to_csv(csv_path, index=False)

    weights_path = OUTPUT_DIR / "ensemble_val_weights.csv"
    pd.DataFrame([{"model": k, "weight": v, "val_MAE": val_maes[k]} for k, v in weights.items()]).to_csv(
        weights_path, index=False
    )

    plt.figure(figsize=(11, 4))
    plt.plot(test["date"], y_test, label="Actual", color="black", linewidth=1.5)
    for name, style in zip(
        ["ridge", "random_forest", "gradient_boosting"],
        ["--", ":", "-."],
    ):
        if name in test_preds:
            plt.plot(test["date"], test_preds[name], linestyle=style, alpha=0.75, label=name)
    plt.plot(test["date"], ensemble_mean_test, label="Ensemble (mean)", color="darkgreen", linewidth=1.8)
    plt.plot(
        test["date"],
        ensemble_weighted_test,
        label="Ensemble (val-weighted)",
        color="purple",
        linewidth=2,
        linestyle=(0, (3, 1)),
    )
    plt.title("Test window: models + mean vs validation-weighted ensemble")
    plt.xlabel("Date")
    plt.ylabel("°C")
    plt.legend(loc="best", fontsize=7)
    plt.xticks(rotation=45)
    plt.tight_layout()
    fig_path = OUTPUT_DIR / "forecast_ensemble_comparison.png"
    plt.savefig(fig_path, dpi=150)
    plt.close()

    test_metrics_only = report[report["split"] == "test"].set_index("model")
    best_mae = test_metrics_only["MAE"].idxmin()

    return {
        "comparison_csv": str(csv_path),
        "weights_csv": str(weights_path),
        "val_maes": val_maes,
        "ensemble_weights": weights,
        "figure": str(fig_path),
        "best_test_mae_model": best_mae,
        "ensemble_mean_test_metrics": metrics(y_test, ensemble_mean_test),
        "ensemble_weighted_test_metrics": metrics(y_test, ensemble_weighted_test),
    }
