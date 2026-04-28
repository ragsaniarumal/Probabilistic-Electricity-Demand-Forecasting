from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_pinball_loss, mean_squared_error


def point_metrics(y, pred):
    return {
        'mae': float(mean_absolute_error(y, pred)),
        'rmse': float(mean_squared_error(y, pred) ** 0.5),
    }


def interval_metrics(y, lower, median, upper, lower_q=0.1, upper_q=0.9):
    y = np.asarray(y)
    lower = np.asarray(lower)
    median = np.asarray(median)
    upper = np.asarray(upper)
    return {
        'coverage': float(np.mean((y >= lower) & (y <= upper))),
        'mean_interval_width': float(np.mean(upper - lower)),
        'pinball_q10': float(mean_pinball_loss(y, lower, alpha=lower_q)),
        'pinball_q50': float(mean_pinball_loss(y, median, alpha=0.5)),
        'pinball_q90': float(mean_pinball_loss(y, upper, alpha=upper_q)),
    }
