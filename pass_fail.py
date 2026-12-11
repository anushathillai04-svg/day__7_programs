import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Build a labelled dataset and save it as CSV (as used on slide 30)
rng = np.random.default_rng(7)
n = 200
hours = rng.uniform(0, 10, n)
attendance = rng.uniform(50, 100, n)
prev = rng.uniform(30, 95, n)
score = 0.6 * hours + 0.05 * attendance + 0.04 * prev - 9.25 + rng.normal(0, 1.0, n)
passed = (score > 0).astype(int)
df = pd.DataFrame({"study_hours": hours.round(1), "attendance": attendance.round(1),
                   "previous_marks": prev.round(1), "passed": passed})
df.to_csv("student_pass_fail.csv", index=False)
print(df.head()); print("\nClass counts:\n", df["passed"].value_counts())

features = ["study_hours", "attendance", "previous_marks"]
X, y = df[features], df["passed"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("\nAccuracy:", accuracy_score(y_test, pred))
print("Confusion matrix [[TN FP],[FN TP]]:\n", confusion_matrix(y_test, pred))

print("\nClasses:", model.classes_)
print("First 3 probability rows [P(Fail), P(Pass)]:\n",
      model.predict_proba(X_test)[:3].round(3))

# New student: same column names and order as training
new = pd.DataFrame({"study_hours": [5], "attendance": [85], "previous_marks": [60]})
prob = model.predict_proba(new)[0]
print("\nNew student -> class:", model.predict(new)[0],
      "| P(Fail)=%.3f, P(Pass)=%.3f" % tuple(prob))

# Effect of changing the threshold
for t in (0.3, 0.5, 0.7):
    label = int(prob[1] >= t)
    print(f"Threshold {t}: predicted class = {label}")