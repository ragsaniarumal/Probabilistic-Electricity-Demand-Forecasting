# Source notes

UCI documents 52,417 observations sampled every 10 minutes and three power-consumption targets. The source study evaluates calendar and weather predictors with Linear Regression, Decision Tree, Random Forest, SVR, and a feed-forward neural network.

The paper uses RMSE and MAE, a 75%/25% train/test split, and reports the median of 9 runs. It states that Random Forest achieved the best results among the compared models. It also identifies hour and temperature as especially predictive variables.

This repository keeps Random Forest as a source-aligned point baseline, but changes the evaluation protocol to chronological backtesting and adds quantile forecasts for uncertainty estimation. The 10th and 90th percentiles define a nominal 80% prediction interval; actual empirical coverage is computed by the analysis script rather than assumed.
