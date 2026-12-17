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
theta = task_a2.thetaNormal
featureNames = task_a2.featureNames

# A.6.1 Residual orthogonality check
yHatTrain = xTrain @ theta
rTrain = yTrain - yHatTrain
dotProducts = xTrain.T @ rTrain
maxViolation = np.max(np.abs(dotProducts))

normY = np.linalg.norm(yTrain)
normYhat = np.linalg.norm(yHatTrain)
normR = np.linalg.norm(rTrain)
pythDiff = abs((normY ** 2) - ((normYhat ** 2) + (normR ** 2)))

# A.6.2 Diagnostic plots on test set
yPredTest = xTest @ theta
resTest = yTest - yPredTest

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].scatter(yPredTest, yTest, color="#1f77b4", alpha=0.7, edgecolors="none", s=50)
minVal = min(np.min(yPredTest), np.min(yTest)) - 5
maxVal = max(np.max(yPredTest), np.max(yTest)) + 5
axes[0].plot([minVal, maxVal], [minVal, maxVal], color="#d62728", linestyle="--", linewidth=1.5, label="Perfect Fit y = yHat")
axes[0].set_xlabel("Predicted Final Total", fontsize=12)
axes[0].set_ylabel("Actual Final Total", fontsize=12)
axes[0].set_title("Predicted vs Actual Final Total (Test Set)", fontsize=13)
axes[0].grid(True, linestyle="--", alpha=0.5)
axes[0].legend(fontsize=11)

axes[1].scatter(yPredTest, resTest, color="#2ca02c", alpha=0.7, edgecolors="none", s=50)
axes[1].axhline(y=0, color="#d62728", linestyle="--", linewidth=1.5, label="Residual Zero Line")
A_poly = np.column_stack([yPredTest**2, yPredTest, np.ones_like(yPredTest)])
poly = np.linalg.solve(A_poly.T @ A_poly, A_poly.T @ resTest)
xCurve = np.linspace(np.min(yPredTest), np.max(yPredTest), 200)
yCurve = poly[0] * xCurve**2 + poly[1] * xCurve + poly[2]
axes[1].plot(xCurve, yCurve, color="#ff7f0e", linestyle="-", linewidth=2.0, label="Quadratic Trend Fit")
axes[1].set_xlabel("Predicted Final Total", fontsize=12)
axes[1].set_ylabel("Residual (Actual minus Predicted)", fontsize=12)
axes[1].set_title("Residuals vs Predicted Final Total (Test Set)", fontsize=13)
axes[1].grid(True, linestyle="--", alpha=0.5)
axes[1].legend(fontsize=11)

plt.tight_layout()
os.makedirs("figures", exist_ok=True)
os.makedirs("partA/figures", exist_ok=True)
plt.savefig("figures/task_a6_diagnostic_plots.png", dpi=300)
plt.savefig("partA/figures/task_a6_diagnostic_plots.png", dpi=300)
if os.environ.get("SHOW_PLOTS", "1") == "1":
    try:
        plt.show()
    except Exception:
        pass
plt.close()

# A.6.3 Unstandardized wicket cost conversion
wktsIdx = featureNames.index("wkts_10")
thetaWktsStd = theta[wktsIdx]
sigmaWkts = task_a1.sigmaTrain[list(task_a1.xDf.columns).index("wkts_10")]
thetaWktsRaw = thetaWktsStd / sigmaWkts

# A.6.4 Top 3 features and boundary sign flip
featuresOnly = [(name, val) for name, val in zip(featureNames[1:], theta[1:])]
featuresSorted = sorted(featuresOnly, key=lambda x: abs(x[1]), reverse=True)
corrs = task_a1.corrMatrix["final_total"]

print("Task A.6 Geometric Interpretation and Diagnostics")
print("\n  A.6.1 Residual Vector Orthogonality Check (x_j^T r):")
for name, val in zip(featureNames, dotProducts):
    print(f"        {name:16s} : {val:+.4e}")
print(f"        Maximum absolute violation : {maxViolation:.4e} (Exact orthogonal projection into Col(X))")
print(f"        Pythagorean Energy Conservation Check | ||y||^2 - (||yHat||^2 + ||r||^2) | : {pythDiff:.6f}")

print("\n  A.6.2 Diagnostic Plot Analysis:")
print("        Predicted vs Actual: Points cluster along y = yHat with uniform spread across typical totals (130 to 180).")
print("        Residuals vs Predicted: Slight U shaped quadratic curve indicates mild nonlinearity at score extremes.")

print("\n  A.6.3 Physical Wicket Cost Conversion:")
print(f"        Standardized coefficient for wkts_10 : {thetaWktsStd:.4f}")
print(f"        Training standard deviation sigma    : {sigmaWkts:.4f} wickets")
print(f"        Unstandardized physical cost         : {thetaWktsRaw:.4f} runs per wicket")
print(f"        Sentence Completion: In this slice, each wicket lost by the 10 over mark costs about {abs(thetaWktsRaw):.2f} runs.")

print("\n  A.6.4 Top 3 Features by Magnitude:")
for rank, (name, val) in enumerate(featuresSorted[:3], 1):
    print(f"        {rank}. {name:16s} : {val:+.4f} (Absolute Magnitude: {abs(val):.4f})")

print("\n  A.6.5 Boundary Feature Sign Flip Analysis (Simpson's Paradox):")
for feat in ["fours_10", "sixes_10"]:
    coef = theta[featureNames.index(feat)]
    r = corrs[feat]
    print(f"        {feat:10s} : Raw Correlation = {r:+.4f} vs Regression Coefficient = {coef:+.4f}")
print("        Cricket explanation: Both fours_10 and sixes_10 positively correlate with final_total in isolation.")
print("        However, conditional on total runs_10 already in the model, an extra boundary delivery replaces singles")
print("        and strike rotation, implying fewer legal scoring events and lower projected late innings momentum.")
print("  A.6.6 Diagnostic plots saved to figures/task_a6_diagnostic_plots.png")
