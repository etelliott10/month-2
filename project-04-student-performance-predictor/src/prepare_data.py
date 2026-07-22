from pathlib import Path

import pandas as pd


project_root = Path(__file__).resolve().parent.parent
source_path = project_root / "data" / "student_performance.csv"
output_path = project_root / "data" / "student_performance_processed.csv"

students = pd.read_csv(source_path, sep=";")
students["passes_final_course"] = (students["G3"] >= 10).astype(int)
students.to_csv(output_path, index=False)

print(f"Saved {len(students)} student records to {output_path}")
print(f"Pass rate: {students['passes_final_course'].mean():.1%}")
