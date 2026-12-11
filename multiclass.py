from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Scaling helps avoid convergence warnings
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, pred), 3))

sample = [[5.1, 3.5, 1.4, 0.2]]
probs = model.predict_proba(sample)[0]
print("\nSample:", sample[0])
for name, p in zip(iris.target_names, probs):
    print(f"  P({name:10s}) = {p:.3f}")
print("Predicted species:", iris.target_names[model.predict(sample)[0]])