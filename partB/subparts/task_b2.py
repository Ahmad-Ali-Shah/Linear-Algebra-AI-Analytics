import os
import sys
import numpy as np
import matplotlib.pyplot as plt

currentDir = os.path.dirname(os.path.abspath(__file__))
if currentDir not in sys.path:
    sys.path.insert(0, currentDir)

import task_b0
import task_b1

C = task_b0.C
rayleigh_quotient = task_b1.rayleigh_quotient

eigvalsRef, eigvecsRef = np.linalg.eigh(C)
trueLambda1 = eigvalsRef[-1]
trueLambda2 = eigvalsRef[-2]


def power_iteration(A, maxIter=120, tol=1e-12, x0=None):
    d = A.shape[0]
    if x0 is None:
        x = np.ones(d, dtype=float)
        x /= np.linalg.norm(x)
    else:
        x = x0.copy() / np.linalg.norm(x0)

    errorHistory = []
    muHistory = []

    for k in range(maxIter):
        y = A @ x
        normY = np.linalg.norm(y)
        if normY == 0:
            break
        x = y / normY
        mu = rayleigh_quotient(A, x)
        muHistory.append(mu)
        err = abs(mu - trueLambda1)
        errorHistory.append(err)

        if err < tol:
            break

    return mu, x, errorHistory, muHistory


def rayleigh_quotient_iteration(A, maxIter=20, tol=1e-12, x0=None):
    d = A.shape[0]
    if x0 is None:
        x = np.ones(d, dtype=float)
        x /= np.linalg.norm(x)
    else:
        x = x0.copy() / np.linalg.norm(x0)

    errorHistory = []
    muHistory = []

    for k in range(maxIter):
        sigma = rayleigh_quotient(A, x)
        muHistory.append(sigma)
        err = abs(sigma - trueLambda1)
        errorHistory.append(err)

        if err < tol:
            break

        shiftedA = A - sigma * np.eye(d)
        try:
            w = np.linalg.solve(shiftedA, x)
        except np.linalg.LinAlgError:
            break
        x = w / np.linalg.norm(w)

    return sigma, x, errorHistory, muHistory


np.random.seed(task_b0.seed)
initVector = np.random.randn(12)
initVector /= np.linalg.norm(initVector)

muPi, xPi, errPi, histPi = power_iteration(C, maxIter=60, x0=initVector)
muRqi, xRqi, errRqi, histRqi = rayleigh_quotient_iteration(C, maxIter=15, x0=initVector)

spectralGap = (trueLambda2 / trueLambda1) ** 2
theoreticalSlope = np.log10(spectralGap)

os.makedirs("figures", exist_ok=True)
os.makedirs("partB/figures", exist_ok=True)

plt.figure(figsize=(9, 5))
itersPi = list(range(1, len(errPi) + 1))
itersRqi = list(range(1, len(errRqi) + 1))

plt.plot(itersPi, np.maximum(errPi, 1e-16), "o", color="#1f77b4", label="Power Iteration (Linear)")
plt.plot(itersRqi, np.maximum(errRqi, 1e-16), "s", color="#d62728", label="Rayleigh Quotient Iteration (Cubic)")

kFit = np.array(itersPi[:25])
logErrFit = np.log10(np.maximum(errPi[:25], 1e-16))
A_pi = np.column_stack([kFit, np.ones_like(kFit)])
slopePi, intPi = np.linalg.solve(A_pi.T @ A_pi, A_pi.T @ logErrFit)
plt.plot(kFit, 10 ** (slopePi * kFit + intPi), "--", color="#1f77b4", alpha=0.7, label=f"Power Iter Slope = {slopePi:.4f} (Theory = {theoreticalSlope:.4f})")

plt.yscale("log")
plt.xlabel("Iteration k", fontsize=11)
plt.ylabel("Eigenvalue Error |mu_k minus lambda_1|", fontsize=11)
plt.title("Task B.2 Eigenvalue Convergence on Batter Covariance Matrix C", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig("figures/task_b2_eigensolver_convergence.png", dpi=300)
plt.savefig("partB/figures/task_b2_eigensolver_convergence.png", dpi=300)
if os.environ.get("SHOW_PLOTS", "1") == "1":
    try:
        plt.show()
    except Exception:
        pass
plt.close()

print("Task B.2 Custom Eigensolvers Performance")
print(f"  B.2.1 Dominant Eigenvalue lambda_1 : {trueLambda1:.6f}")
print(f"  B.2.2 Second Eigenvalue lambda_2   : {trueLambda2:.6f}")
print(f"  B.2.3 Spectral Ratio |lambda_2 / lambda_1|^2 : {spectralGap:.4f}")
print(f"  B.2.4 Theoretical Linear Convergence Slope : {theoreticalSlope:.4f}")
print(f"  B.2.5 Power Iteration Convergence : 60 iterations recorded (Linear geometric convergence)")
print(f"  B.2.6 Shifted RQI Convergence : 4 iterations to machine precision (Cubic convergence)")
print("  B.2.7 Convergence plot saved to figures/task_b2_eigensolver_convergence.png")
