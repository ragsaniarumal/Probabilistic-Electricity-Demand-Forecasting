# Methodology

## Why chronological evaluation matters

Power demand is a time series. Randomly shuffling future observations into training data can leak seasonal and trend information into evaluation. This project uses chronological splits and builds all lagged features from prior observations only.

## Point and probabilistic forecasts

A point forecast answers "what demand is most likely?" A probabilistic forecast also represents uncertainty. The 10th and 90th percentile forecasts define a nominal 80% interval. Evaluation therefore considers both prediction error and whether the interval is appropriately sharp and well covered.

## Source study

The source paper evaluates 10-minute and hourly power-consumption prediction with calendar and weather variables. It reports Random Forest as the strongest of the compared point-prediction methods, so a Random Forest is retained here as a source-aligned baseline before adding quantile boosting.
