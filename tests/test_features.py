import pandas as pd
import numpy as np
from src.features import add_history_features


def test_lags_use_past_only():
    n = 1100
    df = pd.DataFrame({
        'DateTime': pd.date_range('2017-01-01', periods=n, freq='10min'),
        'Temperature': np.linspace(10, 20, n),
        'Humidity': 50.0,
        'Wind Speed': 1.0,
        'general diffuse flows': 0.0,
        'diffuse flows': 0.0,
        'Zone 1 Power Consumption': np.arange(n, dtype=float),
        'Zone 2  Power Consumption': np.arange(n, dtype=float),
        'Zone 3  Power Consumption': np.arange(n, dtype=float),
    })
    out = add_history_features(df, 'Zone 1 Power Consumption')
    first = out.iloc[0]
    assert first['Zone 1 Power Consumption_lag_1'] == first['Zone 1 Power Consumption'] - 1
