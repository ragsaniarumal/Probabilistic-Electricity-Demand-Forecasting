from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor


def random_forest_baseline():
    return RandomForestRegressor(
        n_estimators=250,
        min_samples_leaf=2,
        max_features=0.8,
        n_jobs=-1,
        random_state=42,
    )


def point_boosting():
    return HistGradientBoostingRegressor(
        loss='squared_error',
        max_iter=350,
        learning_rate=0.06,
        max_leaf_nodes=31,
        l2_regularization=0.1,
        random_state=42,
    )


def quantile_boosting(q: float):
    return HistGradientBoostingRegressor(
        loss='quantile',
        quantile=q,
        max_iter=350,
        learning_rate=0.06,
        max_leaf_nodes=31,
        l2_regularization=0.1,
        random_state=42,
    )
