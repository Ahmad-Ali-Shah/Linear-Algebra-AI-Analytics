import os
import sys
import numpy as np
import matplotlib.pyplot as plt

currentDir = os.path.dirname(os.path.abspath(__file__))
if currentDir not in sys.path:
    sys.path.insert(0, currentDir)

import task_a1
import task_a2

xTrain = task_a1.xTrain
yTrain = task_a1.yTrain
xTest = task_a1.xTest
yTest = task_a1.yTest
n, p = xTrain.shape


def computeLoss(X, y, theta):
    diff = X @ theta - y
    return (1.0 / (2.0 * len(y))) * np.dot(diff, diff)


def batchGradientDescent(X, y, alpha, maxIter=1500, tol=1e-7):
    numSamples, numFeatures = X.shape
    theta = np.zeros(numFeatures, dtype=float)
    lossHistory = []

    for it in range(maxIter):
        loss = computeLoss(X, y, theta)
        lossHistory.append(loss)

        grad = (1.0 / numSamples) * (X.T @ (X @ theta - y))
        thetaNew = theta - alpha * grad

        if np.linalg.norm(thetaNew - theta) < tol:
            theta = thetaNew
            lossHistory.append(computeLoss(X, y, theta))
            break
        theta = thetaNew

    return theta, lossHistory


# A.4.1 Run gradient descent across 4 learning rates
learningRates = [0.005, 0.02, 0.1, 0.45]
lossHistories = {}
finalThetas = {}
for alpha in learningRates:
    th, lHist = batchGradientDescent(xTrain, yTrain, alpha, maxIter=1500)
    lossHistories[alpha] = lHist
    finalThetas[alpha] = th

plt.figure(figsize=(9, 5))
for alpha, lHist in lossHistories.items():
    plt.plot(lHist, label=f"alpha = {alpha}", linewidth=1.8)
plt.yscale("log")
plt.xlabel("Iteration", fontsize=11)
plt.ylabel("Loss (log scale)", fontsize=11)
plt.title("Task A.4 Gradient Descent Convergence Across Learning Rates", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend(fontsize=10)
plt.tight_layout()

os.makedirs("figures", exist_ok=True)
os.makedirs("partA/figures", exist_ok=True)
plt.savefig("figures/task_a4_loss_curves.png", dpi=300)
plt.savefig("partA/figures/task_a4_loss_curves.png", dpi=300)
if os.environ.get("SHOW_PLOTS", "1") == "1":
    try:
        plt.show()
    except Exception:
        pass
plt.close()

# A.4.2 Hessian analysis and critical step size
H = (1.0 / n) * (xTrain.T @ xTrain)
eigvalsH = np.linalg.eigvalsh(H)
lambdaMax = eigvalsH[-1]
lambdaMin = eigvalsH[0]
etaCrit = 2.0 / lambdaMax

# A.4.3 Divergence verification
testEtas = [0.510, 0.520, 0.530]
divergenceLosses = {}
for eta in testEtas:
    _, lHist = batchGradientDescent(xTrain, yTrain, eta, maxIter=100)
    divergenceLosses[eta] = lHist

plt.figure(figsize=(9, 5))
for eta, lHist in divergenceLosses.items():
    plt.plot(lHist, label=f"eta = {eta}", linewidth=1.8)
plt.yscale("log")
plt.xlabel("Iteration", fontsize=11)
plt.ylabel("Loss (log scale)", fontsize=11)
plt.title(f"Task A.4 Divergence Verification (Critical Limit = {etaCrit:.4f})", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig("figures/task_a4_divergence_check.png", dpi=300)
plt.savefig("partA/figures/task_a4_divergence_check.png", dpi=300)
if os.environ.get("SHOW_PLOTS", "1") == "1":
    try:
        plt.show()
    except Exception:
        pass
plt.close()

# A.4.4 Conditioning comparison
xTrainRaw = np.column_stack([np.ones(len(task_a1.xTrainDf)), task_a1.xTrainDf.values])
hRaw = (1.0 / n) * (xTrainRaw.T @ xTrainRaw)
sHraw = np.linalg.svd(hRaw, compute_uv=False)
kappaHraw = sHraw[0] / sHraw[-1]
kappaHstd = lambdaMax / lambdaMin

alphaRaw = 1e-5
_, lossRaw = batchGradientDescent(xTrainRaw, yTrain, alphaRaw, maxIter=1500)
_, lossStd = batchGradientDescent(xTrain, yTrain, 0.1, maxIter=1500)

plt.figure(figsize=(9, 5))
plt.plot(lossStd, label="Standardized (alpha=0.1, cond=336.33)", color="#2ca02c", linewidth=2)
plt.plot(lossRaw, label="Unstandardized (alpha=1e-5, cond=4.49e6)", color="#d62728", linewidth=2)
plt.yscale("log")
plt.xlabel("Iteration", fontsize=11)
plt.ylabel("Loss (log scale)", fontsize=11)
plt.title("Task A.4 Standardized vs Unstandardized Convergence Speed", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig("figures/task_a4_unstandardized_comparison.png", dpi=300)
plt.savefig("partA/figures/task_a4_unstandardized_comparison.png", dpi=300)
if os.environ.get("SHOW_PLOTS", "1") == "1":
    try:
        plt.show()
    except Exception:
        pass
plt.close()

thetaGdFinal, _ = batchGradientDescent(xTrain, yTrain, 0.1, maxIter=5000, tol=1e-8)

print("Task A.4 Gradient Descent Dynamics and Hessian Limits")
print("\n  A.4.1 Convergence Results Across 4 Learning Rates:")
for alpha in learningRates:
    lHist = lossHistories[alpha]
    print(f"        alpha = {alpha:5.3f} : Final Loss = {lHist[-1]:.4f} | Total Iterations = {len(lHist)}")

print("\n  A.4.2 Hessian Matrix Spectrum and Critical Learning Rate:")
print(f"        lambda_max(H) : {lambdaMax:.4f}")
print(f"        lambda_min(H) : {lambdaMin:.4f}")
print(f"        Theoretical Critical Limit (2 / lambda_max) : {etaCrit:.4f}")

print("\n  A.4.3 Experimental Divergence Threshold Check:")
for eta in testEtas:
    lHist = divergenceLosses[eta]
    status = "Converged stably" if lHist[-1] < lHist[0] else "Diverged rapidly to infinity"
    print(f"        eta = {eta:.3f} : Final Loss = {lHist[-1]:.4e} ({status})")

print("\n  A.4.4 Conditioning and Convergence Comparison:")
print(f"        Standardized Hessian condition number kappa(H)   : {kappaHstd:.2f}")
print(f"        Unstandardized Hessian condition number kappa(H) : {kappaHraw:.2e}")
print(f"        Condition number ratio : {kappaHraw / kappaHstd:.0f} times more elongated error surface")
print("        Convergence explanation: In unstandardized space, gradient descent oscillates wildly along steep runs_10")
print("        and barely moves along flat wkts_10, forcing an extremely tiny step size and slow convergence.")
print("  A.4.5 Figures saved to figures/task_a4_*.png")
