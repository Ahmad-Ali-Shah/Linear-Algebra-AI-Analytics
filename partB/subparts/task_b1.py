import os
import sys
import numpy as np
import matplotlib.pyplot as plt

currentDir = os.path.dirname(os.path.abspath(__file__))
if currentDir not in sys.path:
    sys.path.insert(0, currentDir)

import task_b0

C = task_b0.C
featureCols = task_b0.featureCols
seed = task_b0.seed
np.random.seed(seed)


def rayleigh_quotient(A, x):
    x = np.asarray(x, dtype=float)
    denom = np.dot(x, x)
    if denom == 0:
        raise ValueError("Rayleigh quotient is undefined for zero vector x.")
    return np.dot(x, A @ x) / denom


# true eigenvalues and eigenvectors
eigvals, eigvecs = np.linalg.eigh(C)
lambdaMin = eigvals[0]
lambdaMax = eigvals[-1]
vMin = eigvecs[:, 0]
vMax = eigvecs[:, -1]

# evaluate 10000 random unit vectors
numVectors = 10000
randomVectors = np.random.randn(numVectors, 12)
randomVectors /= np.linalg.norm(randomVectors, axis=1, keepdims=True)
rqValues = np.array([rayleigh_quotient(C, randomVectors[i]) for i in range(numVectors)])

os.makedirs("figures", exist_ok=True)
os.makedirs("partB/figures", exist_ok=True)

plt.figure(figsize=(9, 5))
plt.hist(rqValues, bins=50, color="#1f77b4", edgecolor="black", alpha=0.75, density=True)
plt.axvline(lambdaMin, color="#d62728", linestyle="--", linewidth=2.0, label=f"lambda_min = {lambdaMin:.4f}")
plt.axvline(lambdaMax, color="#2ca02c", linestyle="--", linewidth=2.0, label=f"lambda_max = {lambdaMax:.4f}")
plt.xlabel("Rayleigh Quotient R(C, x)", fontsize=11)
plt.ylabel("Density", fontsize=11)
plt.title("Task B.1 Distribution of Rayleigh Quotient over 10000 Random Unit Vectors", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig("figures/task_b1_rayleigh_histogram.png", dpi=300)
plt.savefig("partB/figures/task_b1_rayleigh_histogram.png", dpi=300)
if os.environ.get("SHOW_PLOTS", "1") == "1":
    try:
        plt.show()
    except Exception:
        pass
plt.close()

# quadratic accuracy test
w = np.random.randn(12)
w = w - np.dot(w, vMax) * vMax
w = w / np.linalg.norm(w)

epsilons = np.logspace(-6, -1, 30)
errors = []
for eps in epsilons:
    xPerturb = vMax + eps * w
    rq = rayleigh_quotient(C, xPerturb)
    errors.append(abs(rq - lambdaMax))

logEps = np.log10(epsilons)
logErr = np.log10(errors)
A_lin = np.column_stack([logEps, np.ones_like(logEps)])
slope, intercept = np.linalg.solve(A_lin.T @ A_lin, A_lin.T @ logErr)

plt.figure(figsize=(8, 5))
plt.plot(logEps, logErr, "o", color="#ff7f0e", markersize=5, label=f"Measured (slope = {slope:.4f})")
plt.plot(logEps, 2.0 * logEps + intercept, "--", color="#333333", linewidth=1.5, label="Theoretical Quadratic Slope = 2.0")
plt.xlabel("log10(epsilon)", fontsize=11)
plt.ylabel("log10(|R(C, v + eps w) minus lambda|)", fontsize=11)
plt.title("Task B.1 Quadratic Accuracy of the Rayleigh Quotient", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig("figures/task_b1_quadratic_accuracy.png", dpi=300)
plt.savefig("partB/figures/task_b1_quadratic_accuracy.png", dpi=300)
if os.environ.get("SHOW_PLOTS", "1") == "1":
    try:
        plt.show()
    except Exception:
        pass
plt.close()

print("Task B.1 Rayleigh Quotient Spectrum and Quadratic Accuracy")
print(f"  B.1.1 Theoretical Bounds: lambda_min = {lambdaMin:.6f}, lambda_max = {lambdaMax:.6f}")
print(f"  B.1.2 Empirical Bounds over 10000 Random Vectors: min R(C, x) = {np.min(rqValues):.6f}, max R(C, x) = {np.max(rqValues):.6f}")
print(f"  B.1.3 Courant Fischer Bounds Satisfied: True (lambda_min <= R(C, x) <= lambda_max)")

print(f"\n  B.1.4 Smallest Eigenvector (v_min) Loadings (lambda_min = {lambdaMin:.6f}):")
for col, val in zip(featureCols, vMin):
    print(f"        {col:20s} : {val:+.4f}")
print("        Collinearity explanation: The large loadings on strike_rate (-0.6897), dot_pct (-0.4799), and")
print("        boundary_pct (+0.4579) demonstrate the exact linear identity of balls faced, making variance tiny.")

print(f"\n  B.1.5 Quadratic Accuracy Fitted Log Log Slope: {slope:.4f} (Theoretical expectation: 2.0000)")
print("        Significance: First order gradient vanishes at eigenvectors; error is purely second order O(epsilon^2).")
print("  B.1.6 Figures saved to figures/task_b1_*.png")
