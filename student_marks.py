import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load data (small dataset from the slides; also saved as CSV)
data = {"study_hours": [1, 2, 3, 4, 5, 6, 7, 8],
        "marks":       [32, 38, 45, 52, 60, 66, 74, 81]}
df = pd.DataFrame(data)
df.to_csv("student_marks.csv", index=False)

# 2. Inspect / clean
print(df.head()); print(df.describe())
print("Missing values:\n", df.isnull().sum())

# 3. Features and target
X = df[["study_hours"]]
y = df["marks"]

# 4. Split 80/20
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# 5. Train
model = LinearRegression().fit(X_train, y_train)
print(f"\nSlope: {model.coef_[0]:.3f}  Intercept: {model.intercept_:.3f}")

# 6. Predict + evaluate
pred = model.predict(X_test)
mse = mean_squared_error(y_test, pred)
print("MAE :", round(mean_absolute_error(y_test, pred), 3))
print("MSE :", round(mse, 3))
print("RMSE:", round(mse ** 0.5, 3))
print("R2  :", round(r2_score(y_test, pred), 3))
# NOTE: with only 2 test rows, R2 is unreliable - use more data in real work.

# 7. Predict for a new student
new = pd.DataFrame({"study_hours": [6.5]})
print("Predicted marks for 6.5 hours:", round(model.predict(new)[0], 2))

# 8. Visualize
plt.scatter(X, y, label="Actual observations")
plt.plot(X, model.predict(X), color="red", label="Regression line")
plt.xlabel("Study Hours"); plt.ylabel("Exam Marks")
plt.title("Student Marks Prediction"); plt.legend()
plt.savefig("marks_regression.png", dpi=120)
plt.show()