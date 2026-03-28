# Weather trend forecasting (PM Accelerator — Data Science assessment)

*Repository:* [PMAccelerator-Data-Scientist-Technical-Assignment](https://github.com/BlackRuffians/PMAccelerator-Data-Scientist-Technical-Assignment)

This project fulfills **Basic and Advanced** requirements for the *Tech Assessment: Weather Trend Forecasting*: cleaning and preprocessing, EDA (temperature and precipitation), **`last_updated`–based** forecasting with metrics, **IsolationForest anomaly detection**, **multiple models plus a mean ensemble**, and **climate, air quality, feature importance (RF + permutation), spatial, and geographic** analyses.

## PM Accelerator (mission)

PM Accelerator helps people grow in product management through training and career support. Through the non-profit **PMA KIDS**, the organization aims to offer free product-management education to teenagers from underserved families, reduce financial barriers, and support educational fairness — with a long-term goal of establishing **200 schools worldwide over the next 20 years** to empower more young people and foster diversity in tech.

Source: [pmaccelerator.io](https://pmaccelerator.io/) / [about PMA KIDS](https://www.pmaccelerator.io/about-us#section-1715252947844).

## Dataset

1. Download **World Weather Repository** from Kaggle:  
   [https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository](https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository)
2. Place the main CSV in the `data/` folder as **`Global Weather Repository.csv`** (or one of the alternate names listed in `weather_project/io_utils.py`).

For a quick local check without Kaggle, copy `sample_data/Global Weather Repository.csv` into `data/` (same filename).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

This writes figures and metrics under `outputs/` and a short JSON summary to `outputs/run_summary.json`.

## Project layout

| Path | Purpose |
|------|--------|
| `main.py` | End-to-end pipeline entrypoint |
| `weather_project/io_utils.py` | Dataset path resolution and load |
| `weather_project/cleaning.py` | Missing values, IQR winsorization, z-score normalization |
| `weather_project/eda.py` | Distributions, time aggregates, correlation heatmap |
| `weather_project/forecast.py` | Daily series from `last_updated`, lag features, Ridge baseline |
| `weather_project/ensemble_forecast.py` | Ridge, linear, RF, GBT + **mean ensemble**; comparison CSV/plot |
| `weather_project/advanced_analysis.py` | Anomalies, climate, air quality, importances, spatial, country plots |
| `weather_project/geo_continent.py` | `country` → `_continent` mapping for regional series |
| `REPORT.md` | Written report for submission |
| `report.html` | Optional dashboard (open from repo root) |

## Methodology (short)

- **Cleaning:** Parse `last_updated` (or epoch) to UTC-naive `_ts`, drop invalid dates, median-impute numeric gaps, winsorize key weather numerics at IQR fences, add `StandardScaler` z-columns for modelling-ready features.
- **EDA:** Histograms for temperature and precipitation (log1p for rain), daily mean temperature/precip vs date, correlation heatmap across numeric fields.
- **Forecast:** Same daily series and lags; **Ridge** baseline plus **RF / gradient boosting / OLS**, a **mean ensemble**, and a **validation-tail weighted** ensemble (inverse validation MAE → weights in `ensemble_val_weights.csv`). See `forecast_model_comparison.csv`. Metrics: **MAE**, **RMSE**, **R²**, **sMAPE**.
- **Advanced:** **IsolationForest** outliers; monthly mean temp by continent; **air-quality** column auto-detect + correlations; **RandomForest** and **permutation** importance for same-day temperature; **hexbin** lat/lon; **country** boxplots.

## Publishing to GitHub

1. **Create an empty repo** on [github.com/new](https://github.com/new) (no README if you already have one locally). Copy the repo URL, e.g. `https://github.com/YOUR_USER/pm-weather-assessment.git`.

2. **In this project folder** (first time only):

```bash
cd c:\Users\Pranav\Desktop\PMAccelrator2
git init
git add .
git commit -m "Weather forecasting assessment: basic + advanced pipeline"
git branch -M main
git remote add origin https://github.com/YOUR_USER/YOUR_REPO.git
git push -u origin main
```

3. **If the repo already exists** with a commit on GitHub, use `git pull origin main --allow-unrelated-histories` once (resolve conflicts if any), then `git push`.

4. **Assessment:** the brief asks for a **public** repo or a private repo with collaborators invited. Your **submission link** is the GitHub URL of the repo (e.g. `https://github.com/YOUR_USER/YOUR_REPO`).

5. **Do not commit huge CSVs** if the file is large: `data/*.csv` is gitignored; keep Kaggle data local or document download steps (already in README).

## Submission checklist

- [ ] Replace sample data with the real Kaggle CSV in `data/`.
- [ ] Run `python main.py` and refresh figures in `outputs/`.
- [ ] Read `REPORT.md` and, if useful, open `report.html`.
- [ ] Record a **1–2 minute demo video** (code + outputs) and add the link to your Google Form submission.
- [ ] Push to a **public** GitHub repo (or invite `community@pmaccelerator.io` and `hr@pmaccelerator.io` if private).
