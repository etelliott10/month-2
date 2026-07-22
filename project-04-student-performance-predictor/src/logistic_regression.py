from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# Find the project folder so the script works from any terminal location.
project_root = Path(__file__).resolve().parent.parent
data_path = project_root / "data" / "student_performance_processed.csv"

# Load the data with the pass/fail target created by prepare_data.py.
students = pd.read_csv(data_path)

# Predict whether a student passes the final course.
target = "passes_final_course"
# Exclude final and earlier grades so the classifier is an early-warning model.
excluded_columns = ["G1", "G2", "G3", "passes_final_course"]

X = students.drop(columns=excluded_columns)
y = students[target]

# Encode text categories and preserve numeric features.
categorical_columns = X.select_dtypes(include="object").columns
numeric_columns = X.select_dtypes(exclude="object").columns
preprocessor = ColumnTransformer(
    [
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
        ("numeric", "passthrough", numeric_columns),
    ]
)

# Give extra importance to the smaller non-passing class.
model = Pipeline(
    [
        ("preprocessor", preprocessor),
        ("classification", LogisticRegression(class_weight="balanced", max_iter=1_000)),
    ]
)

# Preserve the pass/fail ratio in both training and test data.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

model.fit(X_train, y_train)

# A higher pass threshold flags more students as potentially at risk.
pass_probabilities = model.predict_proba(X_test)[:, 1]
pass_threshold = 0.50
predictions = (pass_probabilities >= pass_threshold).astype(int)

# Recall for class 0 shows how many at-risk students were correctly identified.
print("Classification report:")
print(classification_report(y_test, predictions, target_names=["Does not pass", "Passes"]))
print("Confusion matrix:")
print(confusion_matrix(y_test, predictions))

# Compare alert thresholds before choosing one for an early-warning workflow.
print("\nAt-risk student metrics by pass threshold:")
for threshold in [0.40, 0.50, 0.60, 0.70]:
    threshold_predictions = (pass_probabilities >= threshold).astype(int)
    print(
        f"{threshold:.0%} threshold — "
        f"precision: {precision_score(y_test, threshold_predictions, pos_label=0, zero_division=0):.2f}, "
        f"recall: {recall_score(y_test, threshold_predictions, pos_label=0, zero_division=0):.2f}, "
        f"F1: {f1_score(y_test, threshold_predictions, pos_label=0, zero_division=0):.2f}"
    )
