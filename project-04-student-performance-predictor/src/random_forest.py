from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# Find the project folder so the script works from any terminal location.
project_root = Path(__file__).resolve().parent.parent
data_path = project_root / "data" / "student_performance_processed.csv"

# Load the prepared UCI student-performance data.
students = pd.read_csv(data_path)

# G3 is the final grade we want to predict.
target = "G3"
# Exclude prior grades to avoid revealing the final grade to the model.
excluded_columns = ["G1", "G2", "G3", "passes_final_course"]

# X contains the model inputs; y contains the final grades.
X = students.drop(columns=excluded_columns)
y = students[target]

# Identify text categories and numeric features for preprocessing.
categorical_columns = X.select_dtypes(include="object").columns
numeric_columns = X.select_dtypes(exclude="object").columns

# Convert text categories to numeric columns and keep numeric values unchanged.
preprocessor = ColumnTransformer(
    [
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
        ("numeric", "passthrough", numeric_columns),
    ]
)

# Train an ensemble of decision trees and average their predictions.
model = Pipeline(
    [
        ("preprocessor", preprocessor),
        (
            "regression",
            RandomForestRegressor(
                n_estimators=300,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]
)

# Keep the exact same test split as Linear Regression for a fair comparison.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

# Fit the forest using training students, then evaluate unseen students.
model.fit(X_train, y_train)
predictions = model.predict(X_test)

# MAE is average error; R² is the fraction of grade variation explained.
print(f"MAE: {mean_absolute_error(y_test, predictions):.2f} grade points")
print(f"R²: {r2_score(y_test, predictions):.3f}")
