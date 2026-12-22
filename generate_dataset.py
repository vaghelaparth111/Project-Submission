"""Generates student_performance.csv (synthetic but realistic data, 1000 students).
Run once:  python generate_dataset.py
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 1000

gender = rng.choice(["Male", "Female"], N)
age = rng.integers(15, 20, N)
study_hours = np.clip(rng.normal(3.5, 1.6, N), 0.2, 9).round(1)
attendance = np.clip(rng.normal(80, 12, N), 35, 100).round(1)
previous_score = np.clip(rng.normal(62, 15, N), 15, 100).round(1)
sleep_hours = np.clip(rng.normal(7, 1.1, N), 4, 10).round(1)
internet = rng.choice(["Yes", "No"], N, p=[0.85, 0.15])
parent_edu = rng.choice(["High School", "Bachelor", "Master", "PhD"], N, p=[0.40, 0.35, 0.20, 0.05])
income = rng.choice(["Low", "Medium", "High"], N, p=[0.30, 0.50, 0.20])
extra = rng.choice(["Yes", "No"], N, p=[0.45, 0.55])
tutoring = rng.choice(["Yes", "No"], N, p=[0.30, 0.70])
assignments = np.clip(rng.normal(75, 15, N), 20, 100).round(1)
past_failures = rng.choice([0, 1, 2, 3], N, p=[0.70, 0.18, 0.08, 0.04])

edu_bonus = pd.Series(parent_edu).map({"High School": 0, "Bachelor": 1.5, "Master": 2.5, "PhD": 3.0}).values
inc_bonus = pd.Series(income).map({"Low": 0, "Medium": 1.0, "High": 2.0}).values

score = (
    -5
    + 0.30 * previous_score
    + 4.0 * study_hours
    + 0.18 * attendance
    + 0.12 * assignments
    + 1.2 * np.minimum(sleep_hours, 8)
    + edu_bonus + inc_bonus
    + 2.5 * (tutoring == "Yes")
    + 1.5 * (internet == "Yes")
    + 0.8 * (extra == "Yes")
    - 4.5 * past_failures
    - 0.15 * np.maximum(study_hours - 7, 0) * 10
    + rng.normal(0, 4.0, N)
)
final_score = np.clip(score, 0, 100).round(1)

df = pd.DataFrame({
    "gender": gender, "age": age, "study_hours_per_day": study_hours,
    "attendance_percentage": attendance, "previous_exam_score": previous_score,
    "assignment_score": assignments, "sleep_hours": sleep_hours,
    "internet_access": internet, "parental_education": parent_edu,
    "family_income": income, "extracurricular": extra, "tutoring": tutoring,
    "past_failures": past_failures, "final_score": final_score,
})
df["result"] = np.where(df.final_score >= 50, "Pass", "Fail")
df.to_csv("student_performance.csv", index=False)
print(df.shape, df.result.value_counts().to_dict())
print(df.describe().T[["mean", "min", "max"]])
