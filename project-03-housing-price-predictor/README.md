## Results

I compared a baseline, Linear Regression, and Random Forest model.

- Baseline MAE: $7,225.25
- Linear Regression MAE: $3,177.70
- Random Forest MAE: $94,675.10

Linear Regression achieved the lowest Mean Absolute Error, so it was selected as the final model.

## Limitation

This model forecasts Zillow’s city-level home-value index; it does not predict the price of an individual home.

## Results

| Model             |        MAE |
| ----------------- | ---------: |
| Baseline          |  $3,603.17 |
| Linear Regression |    $988.28 |
| Random Forest     | $96,149.66 |

Linear Regression was selected because it had the lowest average prediction error.

## Forecast

Predicted Salt Lake City Zillow Home Value Index for July 2026: **$581,803.89**.

> This forecasts Zillow's city-level home-value index, not an individual home's sale price.

## Model Evaluation

![Actual vs. predicted Salt Lake City home values](assets/actual_vs_predicted.png)
