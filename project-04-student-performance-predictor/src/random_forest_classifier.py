from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# Find the project folder so the script works from any terminal location.
project_root = Path(__file__).resolve().parent.parent
data_path = project_root / "data" / "student_performance_processed.csv"

# Load the prepared student data and the pass/fail target.
students = pd.read_csv(data_path)
target = "passes_final_course"
excluded_columns = ["G1", "G2", "G3", "passes_final_course"]

X = students.drop(columns=excluded_columns)
y = students[target]

# Prepare categorical text and numeric columns for the model.
categorical_columns = X.select_dtypes(include="object").columns
numeric_columns = X.select_dtypes(exclude="object").columns
preprocessor = ColumnTransformer(
    [
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
        ("numeric", "passthrough", numeric_columns),
    ]
)

# Balance classes so the model gives attention to students who may not pass.
model = Pipeline(
    [
        ("preprocessor", preprocessor),
        (
            "classification",
            RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]
)

# Use the same balanced test split as Logistic Regression for fair comparison.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

model.fit(X_train, y_train)
predictions = model.predict(X_test)

# Compare recall for "Does not pass" with the Logistic Regression model.
print("Classification report:")
print(classification_report(y_test, predictions, target_names=["Does not pass", "Passes"]))
print("Confusion matrix:")
print(confusion_matrix(y_test, predictions))
