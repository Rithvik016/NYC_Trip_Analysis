# NYC Taxi Trip Duration — Data Mining Project

A full data mining pipeline on the [NYC Taxi Trip Duration](https://www.kaggle.com/c/nyc-taxi-trip-duration) dataset: preprocessing and feature engineering, weather data integration, demand classification, trip duration regression, and spatial clustering of pickup locations.

## Pipeline Overview

1. **Data Loading & Exploration** — initial inspection of the raw trip dataset
2. **Preprocessing & Feature Engineering**
   - Outlier removal (trips > 4 hours dropped)
   - Haversine distance calculation between pickup/dropoff coordinates
   - Trip classification into `normal`, `cancellation`, `idle`, `round_trip`
   - Geographic bounding-box filter to remove GPS errors outside NYC
3. **Weather Data Integration** — merges NOAA weather data (temperature, precipitation, snowfall) with trips by date, and engineers `rain_peak` / `snow_peak` interaction features
4. **Demand Classification** — Random Forest (GridSearchCV-tuned) predicting "High" vs "Normal" demand per spatial-temporal grid, using weather and time features
5. **Trip Duration Regression** — XGBoost regressor predicting log-transformed trip duration (RMSE ≈ 314 seconds)
6. **Spatial Clustering** — DBSCAN and KMeans clustering of pickup locations to identify dominant pickup zones across NYC

Full methodology, preprocessing rationale, and business interpretation are in `Final Project Report.pdf`.

## Contents

| File | Description |
|---|---|
| `nyc_taxi_analysis.ipynb` | Main notebook — full pipeline, code + plots + analysis |
| `Final Project Report.pdf` | Written report: methodology, results, and business insights |
| `weather.csv` | NOAA daily weather data for NYC |

> **Note:** `train.csv`, `train2.csv`, and `train2_with_weather.csv` are **not included** in this repo — they're either third-party competition data or fully regenerable from the notebook itself. See below.

## Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Get the data

1. Download `train.csv` from the [Kaggle NYC Taxi Trip Duration competition](https://www.kaggle.com/c/nyc-taxi-trip-duration/data) and place it in this folder.
2. `weather.csv` is already included.
3. Run the notebook's first ~10 cells (Data Loading → Geographic Bounding Box Filter → Weather Integration) to regenerate `train2.csv` and `train2_with_weather.csv` locally — every later section (classification, regression, clustering) reads from these.

### 3. Run the notebook

```bash
jupyter notebook nyc_taxi_analysis.ipynb
```

## Tech Stack

- Python, pandas, NumPy
- scikit-learn (Random Forest, DBSCAN, KMeans, preprocessing pipelines)
- XGBoost
- Matplotlib, Seaborn

## Author

Rithvik Macha
