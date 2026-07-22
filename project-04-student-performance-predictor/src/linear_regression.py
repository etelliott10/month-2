from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# Find the project folder so the script works from any terminal location.
project_root = Path(__file__).resolve().parent.parent
data_path = project_root / "data" / "student_performance_processed.csv"

# Load the prepared UCI student-performance data into a table.
students = pd.read_csv(data_path)

# G3 is the final grade we want to predict.
target = "G3"
# Remove the target, pass/fail label, and earlier grades that would leak answers.
excluded_columns = ["G1", "G2", "G3", "passes_final_course"]

# X contains the model inputs; y contains the correct final grades.
X = students.drop(columns=excluded_columns)
y = students[target]

# Separate text categories from numerical values so each receives correct preprocessing.
categorical_columns = X.select_dtypes(include="object").columns
numeric_columns = X.select_dtypes(exclude="object").columns

# One-hot encode categories and keep numerical columns unchanged.
preprocessor = ColumnTransformer(
    [
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
        ("numeric", "passthrough", numeric_columns),
    ]
)

# Build one pipeline so preprocessing happens consistently during training and prediction.
model = Pipeline(
    [
        ("preprocessor", preprocessor),
        ("regression", LinearRegression()),
    ]
)

# Reserve 20% of the data for an unbiased final evaluation.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Learn relationships between the input features and final grades.
model.fit(X_train, y_train)
# Generate final-grade predictions for students the model did not train on.
predictions = model.predict(X_test)

# MAE measures the average prediction error; R² measures explained variation.
print(f"MAE: {mean_absolute_error(y_test, predictions):.2f} grade points")
print(f"R²: {r2_score(y_test, predictions):.3f}")
