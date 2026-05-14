from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.data import ZONE_COLUMNS, fetch_power_data
from src.features import add_history_features, feature_columns
from src.metrics import interval_metrics, point_metrics
from src.models import point_boosting, quantile_boosting, random_forest_baseline

RESULTS = Path('results')
RESULTS.mkdir(exist_ok=True)


def split_chronological(df, train_frac=0.70, val_frac=0.15):
    n = len(df)
    a = int(n * train_frac)
    b = int(n * (train_frac + val_frac))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def seasonal_naive(test, target, lag=144):
    return test[f'{target}_lag_{lag}'].to_numpy()


def run_zone(raw, target):
    data = add_history_features(raw, target)
    train, val, test = split_chronological(data)
    features = feature_columns(data, target)
    X_train, y_train = train[features], train[target]
    X_val, y_val = val[features], val[target]
    X_test, y_test = test[features], test[target]

    baseline = seasonal_naive(test, target)
    rf = random_forest_baseline().fit(X_train, y_train)
    point = point_boosting().fit(X_train, y_train)
    q10 = quantile_boosting(0.10).fit(X_train, y_train)
    q50 = quantile_boosting(0.50).fit(X_train, y_train)
    q90 = quantile_boosting(0.90).fit(X_train, y_train)

    p_rf = rf.predict(X_test)
    p_point = point.predict(X_test)
    p10 = q10.predict(X_test)
    p50 = q50.predict(X_test)
    p90 = q90.predict(X_test)

    return {
        'n_train': len(train),
        'n_validation': len(val),
        'n_test': len(test),
        'seasonal_naive': point_metrics(y_test, baseline),
        'random_forest': point_metrics(y_test, p_rf),
        'gradient_boosting': point_metrics(y_test, p_point),
        'quantile_interval': interval_metrics(y_test, p10, p50, p90),
    }


def main():
    raw = fetch_power_data()
    results = {target: run_zone(raw, target) for target in ZONE_COLUMNS}
    (RESULTS / 'forecast_metrics.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
