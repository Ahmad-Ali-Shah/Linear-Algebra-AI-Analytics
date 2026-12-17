import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

seed = 867
np.random.seed(seed)

# A.1.1 Load data and inspect shapes
df = pd.read_csv("data/variant_3/innings.csv")
rawShape = df.shape
missingSeries = df.isnull().sum()
summaryStats = df[['runs_10', 'wkts_10', 'crr_10', 'runs_last3', 'final_total']].describe().T[['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']]

# A.1.2 Clean missing state
cleanDf = df.dropna(subset=['runs_10']).copy()
removedRows = len(df) - len(cleanDf)

idCols = ['match_id', 'date', 'batting_team', 'bowling_team', 'venue']
dfFeatures = cleanDf.drop(columns=idCols)

numericColsNoCrr = ['runs_10', 'wkts_10', 'fours_10', 'sixes_10', 'dots_10', 'extras_10', 'runs_last3', 'won_toss']
dummiesAll = pd.get_dummies(dfFeatures['period'], dtype=float)

# A.1.3 Dummy trap
xRawTrap1 = np.column_stack([np.ones(len(dfFeatures)), dfFeatures[numericColsNoCrr].values, dummiesAll.values])
sTrap1 = np.linalg.svd(xRawTrap1, compute_uv=False)

# A.1.4 Collinear CRR trap
dummies2 = pd.get_dummies(dfFeatures['period'], drop_first=True, dtype=float)
numericColsWithCrr = ['runs_10', 'crr_10', 'wkts_10', 'fours_10', 'sixes_10', 'dots_10', 'extras_10', 'runs_last3', 'won_toss']

xRawTrap2 = np.column_stack([np.ones(len(dfFeatures)), dfFeatures[numericColsWithCrr].values, dummies2.values])
sTrap2 = np.linalg.svd(xRawTrap2, compute_uv=False)

xCleanRaw = np.column_stack([np.ones(len(dfFeatures)), dfFeatures[numericColsNoCrr].values, dummies2.values])
sClean = np.linalg.svd(xCleanRaw, compute_uv=False)

crr10Series = dfFeatures['crr_10'].copy()

# A.1.5 Correlations and Heatmap
corrFeatures = numericColsNoCrr + ['crr_10', 'final_total']
corrMatrix = dfFeatures[corrFeatures].corr()
corrFinal = corrMatrix['final_total'].sort_values(ascending=False)

plt.figure(figsize=(10, 8))
im = plt.imshow(corrMatrix.values, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(im)
plt.xticks(range(len(corrMatrix.columns)), corrMatrix.columns, rotation=45, ha='right')
plt.yticks(range(len(corrMatrix.columns)), corrMatrix.columns)
for i in range(len(corrMatrix.columns)):
    for j in range(len(corrMatrix.columns)):
        val = corrMatrix.iloc[i, j]
        textColor = "white" if abs(val) > 0.5 else "black"
        plt.text(j, i, f"{val:.2f}", ha="center", va="center", color=textColor, fontsize=9)
plt.title(f"Task A.1 Feature Correlation Heatmap (Variant 3, Seed {seed})", fontsize=12)
plt.tight_layout()

os.makedirs("figures", exist_ok=True)
os.makedirs("partA/figures", exist_ok=True)
plt.savefig("figures/task_a1_correlation_heatmap.png", dpi=300)
plt.savefig("partA/figures/task_a1_correlation_heatmap.png", dpi=300)
if os.environ.get("SHOW_PLOTS", "1") == "1":
    try:
        plt.show()
    except Exception:
        pass
plt.close()

# A.1.6 Train Test Split 80 20
xDf = pd.concat([dfFeatures[numericColsNoCrr], dummies2], axis=1)
y = dfFeatures['final_total'].values

xTrainDf, xTestDf, yTrain, yTest, crrTrain, crrTest = train_test_split(
    xDf, y, crr10Series.values, test_size=0.20, random_state=seed
)

# A.1.7 Manual standardization on training statistics only
muTrain = xTrainDf.mean(axis=0).values
sigmaTrain = xTrainDf.std(axis=0, ddof=0).values

xTrainStd = (xTrainDf.values - muTrain) / sigmaTrain
xTestStd = (xTestDf.values - muTrain) / sigmaTrain

# A.1.8 Design matrix with intercept column of ones
xTrain = np.column_stack([np.ones(len(xTrainStd)), xTrainStd])
xTest = np.column_stack([np.ones(len(xTestStd)), xTestStd])

# Comprehensive point by point terminal report without hyphens
print("Task A.1 Data Preparation")
print(f"  A.1.1 Raw Dataset Shape: {rawShape}")
print("\n  A.1.1.a Missing Values Count by Column:")
for colName, missCount in missingSeries.items():
    print(f"        {colName:16s} : {missCount}")

print("\n  A.1.1.b Numerical Features Summary Statistics:")
print(summaryStats.to_string())

print(f"\n  A.1.2 Cleaned Dataset Shape: {cleanDf.shape} (Removed {removedRows} row due to early match abandonment)")
print("        Cricket explanation: Match abandoned before 10 overs due to rain, having no state.")

print(f"\n  A.1.3 Period Dummy Trap Smallest Singular Value: {sTrap1[-1]:.4e}")
print("        Mathematical explanation: Three dummies sum to the all ones vector, causing exact collinearity with intercept.")

print(f"\n  A.1.4 Collinear CRR Trap Smallest Singular Value: {sTrap2[-1]:.4e}")
print("        Mathematical explanation: crr_10 equals runs_10 divided by 10, creating a linear dependency column.")
print(f"        Smallest Singular Value after dropping crr_10: {sClean[-1]:.4f} (Well conditioned)")

print("\n  A.1.5 Feature Correlations with final_total:")
for feat, cVal in corrFinal.items():
    print(f"        {feat:16s} : {cVal:+.4f}")

print(f"\n  A.1.6 Train Test Split (80 20): Train Matrix {xTrain.shape}, Test Matrix {xTest.shape}")
print(f"  A.1.7 Features Standardized using Training Mean and Variance only (preventing data leakage)")
print("  A.1.8 Design Matrix X constructed with intercept column of ones")
print("  A.1.9 Correlation heatmap saved to figures/task_a1_correlation_heatmap.png")
