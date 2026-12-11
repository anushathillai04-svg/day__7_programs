import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# 1. Identify X and y
df = pd.DataFrame({"study_hours": [1, 2, 3, 4], "marks": [35, 40, 50, 55]})
print("X (feature) :", list(df.columns[:1]))
print("y (target)  :", df.columns[1])

# 2. Prediction using y = 5x + 30
for x in (2, 6, 10):
    print(f"x={x:>2} hours -> predicted marks = {5 * x + 30}")

# 3. fit() learns parameters; predict() uses them on new inputs
model = LinearRegression()
model.fit(df[["study_hours"]], df["marks"])            # learning step
print("After fit(): coef =", model.coef_, " intercept =", round(model.intercept_, 2))
print("predict():", model.predict(pd.DataFrame({"study_hours": [5]})).round(2))

# 4. Probability 0.72 with threshold 0.50
p = 0.72
print("P=0.72, threshold 0.50 ->", "Pass (class 1)" if p >= 0.5 else "Fail (class 0)")

# 5. Sigmoid range
z = np.array([-100, 0, 100])
print("Sigmoid outputs:", (1 / (1 + np.exp(-z))).round(4), "-> always between 0 and 1")