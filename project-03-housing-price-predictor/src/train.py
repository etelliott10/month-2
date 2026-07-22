from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error


FEATURES = [
    "previous_month_value",
    "two_months_ago_value",
    "three_months_ago_value",
    "month",
]
TARGET = "target_home_value"


def load_data(project_root: Path) -> pd.DataFrame:
    data_path = project_root / "data" / "salt_lake_model_data.csv"
    data = pd.read_csv(data_path, parse_dates=["date"])
    return data.sort_values("date")


def train_and_evaluate(data: pd.DataFrame) -> dict:
    split_index = int(len(data) * 0.8)
    train_data = data.iloc[:split_index]
    test_data = data.iloc[split_index:]

    baseline_predictions = test_data["previous_month_value"]
    baseline_mae = mean_absolute_error(test_data[TARGET], baseline_predictions)

    linear_model = LinearRegression()
    linear_model.fit(train_data[FEATURES], train_data[TARGET])
    linear_predictions = linear_model.predict(test_data[FEATURES])
    linear_mae = mean_absolute_error(test_data[TARGET], linear_predictions)

    forest_model = RandomForestRegressor(n_estimators=200, random_state=42)
    forest_model.fit(train_data[FEATURES], train_data[TARGET])
    forest_predictions = forest_model.predict(test_data[FEATURES])
    forest_mae = mean_absolute_error(test_data[TARGET], forest_predictions)

    return {
        "baseline_mae": baseline_mae,
        "forest_mae": forest_mae,
        "forest_model": forest_model,
        "forest_predictions": forest_predictions,
        "linear_mae": linear_mae,
        "linear_model": linear_model,
        "linear_predictions": linear_predictions,
        "test_data": test_data,
    }


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    results = train_and_evaluate(load_data(project_root))

    print(f"Baseline MAE: ${results['baseline_mae']:,.2f}")
    print(f"Linear Regression MAE: ${results['linear_mae']:,.2f}")
    print(f"Random Forest MAE: ${results['forest_mae']:,.2f}")
