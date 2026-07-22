# Student Performance Predictor

Predict final course grades and the likelihood of passing a final course using the UCI Student Performance dataset.

## Goals

1. **Regression:** predict the final grade, `G3`, on a 0–20 scale.
2. **Classification:** predict whether a student passes the final course (`G3 >= 10`).
3. Compare Linear Regression and Random Forest for grade prediction.
4. Use Logistic Regression as an early-warning model for possible non-passing students.

## Data

The project uses the Portuguese-language portion of UCI's Student Performance dataset (649 records). It includes student demographic, family, school, and study-habit attributes.

`G1` and `G2` are excluded from the first model because they are earlier course grades and strongly reveal `G3`. This makes the first model a more useful early-warning model.

The data supports predicting final course performance, not actual graduation from school.

Source: [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student).

## Results

### Final-grade regression

| Model | MAE (grade points) | R² |
| --- | ---: | ---: |
| Linear Regression | 2.16 | 0.160 |
| Random Forest Regressor | **2.05** | **0.188** |

Random Forest is the selected grade-prediction model because it has the lower average error and higher R². The improvement is modest, so predictions should be interpreted as supportive estimates rather than definitive assessments.

### Pass/fail early warning

Logistic Regression is used to flag students who may not pass. A 40% pass-probability threshold was selected because it has the best balance of at-risk precision and recall among the tested thresholds.

| Pass threshold | At-risk precision | At-risk recall | At-risk F1 |
| --- | ---: | ---: | ---: |
| **40% (selected)** | **0.25** | 0.45 | **0.32** |
| 50% | 0.21 | 0.45 | 0.29 |
| 60% | 0.21 | 0.55 | 0.30 |
| 70% | 0.20 | **0.60** | 0.30 |

The selected threshold is an early-warning signal only. It must not be used to make automated decisions about students; any follow-up should be supportive and reviewed by people.

## Structure

- `data/student_performance.csv` — original UCI data.
- `data/student_performance_processed.csv` — data with the pass/fail target.
- `src/prepare_data.py` — creates the processed data.
- `src/linear_regression.py` — final-grade regression baseline.
- `src/random_forest.py` — Random Forest final-grade model.
- `src/logistic_regression.py` — pass/fail early-warning classifier.
- `src/random_forest_classifier.py` — Random Forest pass/fail comparison.

## Run

```bash
python src/prepare_data.py
python src/linear_regression.py
python src/random_forest.py
python src/logistic_regression.py
python src/random_forest_classifier.py
```
