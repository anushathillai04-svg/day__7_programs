import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Synthetic data: price = 50*area + 2000*bedrooms - 300*age + 20000 + noise
rng = np.random.default_rng(42)
n = 100
area = rng.uniform(500, 2500, n)
bedrooms = rng.integers(1, 6, n)
age = rng.uniform(0, 40, n)
price = 50 * area + 2000 * bedrooms - 300 * age + 20000 + rng.normal(0, 5000, n)

df = pd.DataFrame({"area": area, "bedrooms": bedrooms, "age": age, "price": price})
print(df.head())

X = df[["area", "bedrooms", "age"]]
y = df["price"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = LinearRegression().fit(X_train, y_train)

print("\nIntercept:", round(model.intercept_, 2))
for name, coef in zip(X.columns, model.coef_):
    print(f"Coefficient for {name:9s}: {coef:10.2f}")

pred = model.predict(X_test)
print("\nMAE :", round(mean_absolute_error(y_test, pred), 2))
print("RMSE:", round(mean_squared_error(y_test, pred) ** 0.5, 2))
print("R2  :", round(r2_score(y_test, pred), 4))

new_house = pd.DataFrame({"area": [1500], "bedrooms": [3], "age": [10]})
print("\nPredicted price (1500 sqft, 3 bed, 10 yrs):",
      round(model.predict(new_house)[0], 2))