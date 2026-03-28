# Weather trend forecasting — submission report

## PM Accelerator mission

PM Accelerator trains and supports product managers at different career stages. The organization also runs **PMA KIDS**, a non-profit initiative committed to **free product-management education for teenagers from underserved families**, reducing financial barriers and working toward **educational fairness**. The stated long-term vision includes **200 schools worldwide over the next 20 years**, empowering young people and contributing to a more diverse tech industry.

---

## 1. Data and objective

**Source:** Kaggle *World Weather Repository* (daily weather for many locations; 40+ features).  
**Goal:** Meet **Basic** requirements (cleaning, EDA, baseline forecast on `last_updated`) and **Advanced** requirements (anomaly detection, multiple models + ensemble, climate / air quality / feature importance / spatial / geographic analyses).

---

## 2. Data cleaning and preprocessing

| Step | What we did |
|------|-------------|
| **Timestamps** | Detect `last_updated`, `lastupdated`, or `last_updated_epoch`; parse to a single datetime column `_ts`; drop rows that do not parse. |
| **Missing values** | Median imputation for numeric columns; mode fill for low-cardinality text fields. |
| **Outliers** | IQR-based winsorization (1.5×IQR fences) on core numerics such as temperature, precipitation, humidity, wind, pressure — avoids dropping rows while limiting extreme spikes. |
| **Normalization** | `StandardScaler` z-scores added for selected numerics (prefix `z_`) for downstream modelling and fair comparison of scales. |
| **Regions** | `_continent` derived from `country` (or taken from a `continent` column if present) for regional climate and geographic plots. |

Implementation: `weather_project/cleaning.py`, `weather_project/geo_continent.py`.

---

## 3. Exploratory Data Analysis (EDA)

- **Temperature:** Histogram (+ KDE) of `temperature_celsius` to see central tendency and spread.  
- **Precipitation:** Histogram of `log1p(precip_mm)` because rainfall is right-skewed.  
- **Time patterns:** For each calendar day derived from `_ts`, plot **mean temperature** and **mean precipitation** across all rows (global snapshot of “typical” conditions that day).  
- **Correlations:** Heatmap among selected numeric features to spot linear relationships (e.g. humidity vs temperature).

Figures are written to `outputs/` when you run `python main.py` (`eda_*.png`).

---

## 4. Forecasting model

**Target series:** Daily **mean** `temperature_celsius`, grouped by date of `last_updated`.  
**Features:** Lags 1, 2, 3, and 7 days of the target.  
**Algorithm:** **Ridge regression** (L2-regularized linear model) — simple, fast, and easy to explain for an assessment baseline.  
**Split:** Chronological **80% train / 20% test** (no random shuffle, so future is not leaked).

**Metrics (train and test):**

| Metric | Role |
|--------|------|
| MAE | Average absolute error in °C |
| RMSE | Penalizes larger errors |
| R² | Share of variance explained on the split |
| sMAPE | Symmetric percentage error; usable when temperatures cross **0°C** (plain MAPE is misleading there) |

Results are saved to `outputs/forecast_metrics.csv` and `outputs/forecast_test_fit.png`.

---

## 5. Advanced forecasting (multiple models + ensemble)

On the **same lagged daily series** as the baseline, we train and compare:

- **Ridge** (regularized linear)  
- **Ordinary least squares** (linear regression)  
- **Random forest** regressor  
- **Gradient boosting** regressor  

**Ensembles (two simple options):**

1. **Mean** — average of the four models’ predictions.  
2. **Validation-weighted** — the training period is split chronologically: the **last ~15%** of train rows is a mini validation set. Each model is fit on the earlier chunk; we measure **MAE on that tail** and set weights proportional to **1 / MAE** (then renormalize). Models are **refit on the full training set**, and test predictions are combined with those weights. Weights and per-model validation MAE are saved to `outputs/ensemble_val_weights.csv`.

Metrics for every model and both ensembles (train + test) are in `outputs/forecast_model_comparison.csv`. The test-window overlay is in `outputs/forecast_ensemble_comparison.png`.

*Note:* Neither ensemble is guaranteed to beat the best single model on every split; the weighted blend usually helps when some models are much stronger on recent dynamics.

Implementation: `weather_project/ensemble_forecast.py`.

---

## 6. Advanced EDA and analyses

| Topic | Method | Output |
|--------|--------|--------|
| **Anomaly detection** | `IsolationForest` on temperature, humidity, wind, pressure, precipitation | `advanced_anomaly_temp_humidity.png`, `anomaly_detection_summary.csv` |
| **Climate / long-term patterns** | Monthly mean temperature by `_continent` | `advanced_climate_by_continent.png` |
| **Environmental / air quality** | Auto-detect column (`air_quality`, `pm2_5`, `air_quality_US-EPA`, …); correlation heatmap + scatter vs humidity | `advanced_air_quality_*.png` |
| **Feature importance** | `RandomForest` Gini importances + **permutation importance** on numeric predictors of same-day temperature | `advanced_feature_importance_rf.png`, `advanced_feature_importance_permutation.png` |
| **Spatial analysis** | Hexbin of mean temperature over latitude/longitude | `advanced_spatial_temp_hexbin.png` |
| **Geographic patterns** | Boxplots of temperature by `country` (top countries by frequency) | `advanced_geo_temp_by_country.png` |

Implementation: `weather_project/advanced_analysis.py`.

---

## 7. Insights (what to look for in your run)

After running on the **full Kaggle file**, you typically see:

- **Seasonal or drift patterns** in the daily mean temperature line (dataset updates over time).  
- **Precipitation** spiky and sparse — log scaling makes EDA easier to read.  
- **Correlations** highlighting trade-offs (e.g. warmer air holding more moisture in some regimes — exact pattern depends on the sample).
- **Advanced:** a small fraction of rows flagged as multivariate **outliers**; **air-quality** covarying with humidity/wind; **spatial** hot/cold regions in the hexbin; **country** boxplots showing latitude/climate sampling.

On the **small bundled sample CSV**, metrics only sanity-check the pipeline; **use the real dataset for final submission**.

---

## 8. How to reproduce

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
# Place Kaggle CSV in data/ as "Global Weather Repository.csv"
python main.py
```

See **README.md** for paths, layout, and submission notes.

---

## 9. Optional dashboard

Open **`report.html`** in a browser (from the repository root) for a compact summary page that references the PM Accelerator mission and the generated plots under `outputs/`.
