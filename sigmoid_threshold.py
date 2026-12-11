import numpy as np
import matplotlib.pyplot as plt

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

for z in [-10, -2, 0, 2, 10]:
    print(f"sigmoid({z:>3}) = {sigmoid(z):.5f}")

def classify(prob, threshold=0.5):
    return "Pass" if prob >= threshold else "Fail"

for p in [0.82, 0.35, 0.72, 0.50]:
    print(f"P(Pass)={p:.2f} -> threshold 0.50: {classify(p)} | "
          f"threshold 0.80: {classify(p, 0.8)}")

z = np.linspace(-8, 8, 200)
plt.plot(z, sigmoid(z))
plt.axhline(0.5, color="gray", linestyle="--")
plt.axvline(0, color="gray", linestyle="--")
plt.xlabel("z (linear score)"); plt.ylabel("sigmoid(z)")
plt.title("Sigmoid Function")
plt.savefig("sigmoid.png", dpi=120)
plt.show()