from __future__ import annotations

import pandas as pd
from ucimlrepo import fetch_ucirepo

ZONE_COLUMNS = [
    'Zone 1 Power Consumption',
    'Zone 2  Power Consumption',
    'Zone 3  Power Consumption',
]


def fetch_power_data() -> pd.DataFrame:
    dataset = fetch_ucirepo(id=849)
    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()
    df = pd.concat([X, y], axis=1)
    datetime_col = next(c for c in df.columns if c.lower().replace(' ', '') == 'datetime')
    df[datetime_col] = pd.to_datetime(df[datetime_col], dayfirst=False)
    df = df.sort_values(datetime_col).reset_index(drop=True)
    return df.rename(columns={datetime_col: 'DateTime'})
