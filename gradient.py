import numpy as np
from sklearn.linear_model import LinearRegression

X = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=float)
y = np.array([32, 38, 45, 52, 60, 66, 74, 81], dtype=float)

m, c = 0.0, 0.0          # initial parameters
lr = 0.01                # learning rate
epochs = 5000
n = len(X)

for i in range(epochs + 1):
    y_hat = m * X + c
    loss = np.mean((y - y_hat) ** 2)               # MSE
    dm = (-2 / n) * np.sum(X * (y - y_hat))        # d(MSE)/dm
    dc = (-2 / n) * np.sum(y - y_hat)              # d(MSE)/dc
    m -= lr * dm
    c -= lr * dc
    if i % 1000 == 0:
        print(f"epoch {i:5d}  loss={loss:9.4f}  m={m:.4f}  c={c:.4f}")

sk = LinearRegression().fit(X.reshape(-1, 1), y)
print(f"\nGradient descent : m={m:.4f}, c={c:.4f}")
print(f"scikit-learn     : m={sk.coef_[0]:.4f}, c={sk.intercept_:.4f}")