from __future__ import annotations

import numpy as np
import pandas as pd


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    dt = out['DateTime']
    out['hour'] = dt.dt.hour
    out['minute'] = dt.dt.minute
    out['dayofweek'] = dt.dt.dayofweek
    out['month'] = dt.dt.month
    out['dayofyear'] = dt.dt.dayofyear
    out['is_weekend'] = (out['dayofweek'] >= 5).astype(int)
    out['hour_sin'] = np.sin(2 * np.pi * (out['hour'] * 60 + out['minute']) / 1440)
    out['hour_cos'] = np.cos(2 * np.pi * (out['hour'] * 60 + out['minute']) / 1440)
    out['dow_sin'] = np.sin(2 * np.pi * out['dayofweek'] / 7)
    out['dow_cos'] = np.cos(2 * np.pi * out['dayofweek'] / 7)
    return out


def add_history_features(df: pd.DataFrame, target: str) -> pd.DataFrame:
    out = add_calendar_features(df)
    for lag in (1, 6, 144, 1008):
        out[f'{target}_lag_{lag}'] = out[target].shift(lag)
    shifted = out[target].shift(1)
    for window in (6, 36, 144):
        out[f'{target}_roll_mean_{window}'] = shifted.rolling(window).mean()
        out[f'{target}_roll_std_{window}'] = shifted.rolling(window).std()
    return out.dropna().reset_index(drop=True)


def feature_columns(df: pd.DataFrame, target: str):
    excluded = {'DateTime', target, 'Zone 1 Power Consumption', 'Zone 2  Power Consumption', 'Zone 3  Power Consumption'}
    return [c for c in df.columns if c not in excluded]
