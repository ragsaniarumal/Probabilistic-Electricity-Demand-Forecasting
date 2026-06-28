# Probabilistic Electricity Demand Forecasting

Short-horizon electricity-demand forecasting for the three distribution zones in the Tetouan City power-consumption dataset. The project extends a standard point-forecasting workflow with quantile models and prediction intervals so forecast uncertainty is evaluated explicitly rather than reduced to a single number.

## Dataset

The UCI **Power Consumption of Tetouan City** dataset contains 52,417 observations recorded every 10 minutes. It includes weather measurements and power consumption for three distribution networks. The associated source paper compares linear regression, decision tree, random forest, SVR, and feed-forward neural networks and reports random forest as the lowest-error model in its experiments.

## Forecasting setup

- chronological train/validation/test splits
- calendar features from the timestamp
- lagged demand at 10 minutes, 1 hour, 1 day, and 1 week
- rolling means and standard deviations
- weather variables from the source dataset
- seasonal-naive and random-forest point baselines
- gradient-boosted median forecast
- 10th and 90th percentile models forming a nominal 80% prediction interval

## Metrics

Point forecasts are evaluated with MAE and RMSE. Probabilistic forecasts are evaluated with pinball loss, empirical interval coverage, and mean interval width. The 80% interval is treated as a nominal target, not an assumed achieved coverage rate.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_analysis.py
```

Run tests with:

```bash
pytest -q
```

## Repository structure

```text
.
├── run_analysis.py
├── src/
│   ├── data.py
│   ├── features.py
│   ├── metrics.py
│   └── models.py
├── tests/
├── docs/
│   └── methodology.md
└── results/
    └── source_reference.json
```

## Data and attribution

Dataset: **Power Consumption of Tetouan City**, UCI Machine Learning Repository, DOI `10.24432/C5B034`.

The source paper is Abdulwahed Salam and Abdelaaziz El Hibaoui, *Comparison of Machine Learning Algorithms for the Power Consumption Prediction: Case Study of Tetouan City*, IRSEC 2018, DOI `10.1109/IRSEC.2018.8703007`.


## Design choices

The project deliberately keeps a Random Forest benchmark because it matches the strongest model reported by the source study, while HistGradientBoostingRegressor provides a single consistent implementation for both point and quantile forecasts. The resulting comparison separates model accuracy from uncertainty quality and avoids mixing random cross-validation with a time-ordered forecasting problem.
