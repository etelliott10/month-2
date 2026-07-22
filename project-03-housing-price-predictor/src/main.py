from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.train import FEATURES, TARGET, load_data, train_and_evaluate


project_root = Path(__file__).resolve().parent.parent
salt_lake_data = load_data(project_root)
results = train_and_evaluate(salt_lake_data)
test_data = results["test_data"]
model_predictions = results["linear_predictions"]

print(f"Baseline MAE: ${results['baseline_mae']:,.2f}")
print(f"Linear Regression MAE: ${results['linear_mae']:,.2f}")
print(f"Random Forest MAE: ${results['forest_mae']:,.2f}")

plt.scatter(
    salt_lake_data["previous_month_value"],
    salt_lake_data[TARGET],
)
plt.xlabel("Previous Month Home Value")
plt.ylabel("Current Month Home Value")
plt.title("Salt Lake City Home Values")
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(test_data["date"], test_data[TARGET], label="Actual")
plt.plot(test_data["date"], model_predictions, label="Predicted")
plt.xlabel("Date")
plt.ylabel("Home Value ($)")
plt.title("Salt Lake City: Actual vs. Predicted Home Value")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

assets_path = project_root / "assets"
assets_path.mkdir(exist_ok=True)
chart_path = assets_path / "actual_vs_predicted.png"
plt.savefig(chart_path, dpi=150)
plt.show()

latest_row = salt_lake_data.iloc[-1]
forecast_date = latest_row["date"] + pd.DateOffset(months=1)
forecast_features = pd.DataFrame(
    [
        {
            "previous_month_value": latest_row[TARGET],
            "two_months_ago_value": latest_row["previous_month_value"],
            "three_months_ago_value": latest_row["two_months_ago_value"],
            "month": forecast_date.month,
        }
    ]
)
forecast_value = results["linear_model"].predict(forecast_features[FEATURES])[0]

forecast = pd.DataFrame(
    {
        "forecast_date": [forecast_date],
        "predicted_home_value": [forecast_value],
    }
)
forecast.to_csv(project_root / "data" / "next_month_forecast.csv", index=False)

print(f"Saved chart to: {chart_path}")
print(f"Forecast for {forecast_date:%B %Y}: ${forecast_value:,.2f}")
