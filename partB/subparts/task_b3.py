import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

currentDir = os.path.dirname(os.path.abspath(__file__))
if currentDir not in sys.path:
    sys.path.insert(0, currentDir)

import task_b0
import task_b1

C = task_b0.C.copy()
Z = task_b0.Z
featureCols = task_b0.featureCols
playerNames = task_b0.playerNames
roles = task_b0.roles
rayleigh_quotient = task_b1.rayleigh_quotient


def extract_top_pcs(covMat, numPcs=3, maxIter=1000, tol=1e-10):
    A = covMat.copy()
    d = A.shape[0]
    eigenvalues = []
    eigenvectors = []

    for comp in range(numPcs):
        np.random.seed(task_b0.seed + comp)
        x = np.random.randn(d)
        x /= np.linalg.norm(x)

        for it in range(maxIter):
            y = A @ x
            normY = np.linalg.norm(y)
            if normY == 0:
                break
            xNew = y / normY
            if np.linalg.norm(xNew - x) < tol:
                x = xNew
                break
            x = xNew

        lam = rayleigh_quotient(A, x)
        eigenvalues.append(lam)
        eigenvectors.append(x)

        # hotelling deflation
        A = A - lam * np.outer(x, x)

    return np.array(eigenvalues), np.column_stack(eigenvectors)


pcsEigvals, pcsVectors = extract_top_pcs(C, numPcs=3)
totalVariance = np.trace(task_b0.C)
evr = pcsEigvals / totalVariance

# project batters onto 2D PCA space
Z_pca2 = Z @ pcsVectors[:, :2]

pc1Scores = Z_pca2[:, 0]
idxMinPc1 = np.argmin(pc1Scores)
idxMaxPc1 = np.argmax(pc1Scores)

# parity check with sklearn pca
pcaSk = PCA(n_components=3)
pcaSk.fit(Z)
evrSk = pcaSk.explained_variance_ratio_

alignments = []
for i in range(3):
    align = abs(np.dot(pcsVectors[:, i], pcaSk.components_[i]))
    alignments.append(align)

# plot 2D PCA scouting map
os.makedirs("figures", exist_ok=True)
os.makedirs("partB/figures", exist_ok=True)

plt.figure(figsize=(11, 8))
roleColors = {"top": "#1f77b4", "middle": "#2ca02c", "lower": "#d62728"}
for roleName in ["top", "middle", "lower"]:
    mask = (roles == roleName)
    plt.scatter(Z_pca2[mask, 0], Z_pca2[mask, 1], label=f"{roleName} order", color=roleColors[roleName], alpha=0.75, edgecolors="k", s=60)

for idx in [idxMinPc1, idxMaxPc1]:
    plt.annotate(
        playerNames[idx],
        (Z_pca2[idx, 0], Z_pca2[idx, 1]),
        fontsize=10, fontweight="bold",
        xytext=(8, 8), textcoords="offset points",
        arrowprops=dict(arrowstyle="->", color="black", lw=1.2)
    )

famous = ["V Kohli", "DA Warner", "JC Buttler", "Mohammad Rizwan", "GJ Maxwell", "H Klaasen"]
for name in famous:
    if name in playerNames:
        fIdx = np.where(playerNames == name)[0][0]
        plt.annotate(
            name,
            (Z_pca2[fIdx, 0], Z_pca2[fIdx, 1]),
            fontsize=9, color="#333333",
            xytext=(6, 6), textcoords="offset points"
        )

plt.xlabel(f"PC1: Aggression and Boundary Prowess ({evr[0]*100:.1f}% Variance)", fontsize=11)
plt.ylabel(f"PC2: Innings Longevity and Anchor Accumulation ({evr[1]*100:.1f}% Variance)", fontsize=11)
plt.title("Task B.3 Batter Scouting Map via Principal Component Analysis", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig("figures/task_b3_pca_scouting_map.png", dpi=300)
plt.savefig("partB/figures/task_b3_pca_scouting_map.png", dpi=300)
if os.environ.get("SHOW_PLOTS", "1") == "1":
    try:
        plt.show()
    except Exception:
        pass
plt.close()

print("Task B.3 PCA Variance Maximization and Scouting Map")
print(f"  B.3.1 Total Feature Variance trace(C): {totalVariance:.4f}")
print("  B.3.2 Principal Components Explained Variance:")
for i in range(3):
    print(f"        PC{i+1}: Eigenvalue = {pcsEigvals[i]:.4f} | EVR = {evr[i]*100:.2f}%")
print(f"        Cumulative Variance (PC1 + PC2): {(evr[0] + evr[1])*100:.2f}%")

print("\n  B.3.3 PC1 Loadings (Aggression and Boundary Prowess):")
for col, val in zip(featureCols, pcsVectors[:, 0]):
    print(f"        {col:20s} : {val:+.4f}")

print("\n  B.3.4 PC2 Loadings (Innings Longevity and Strike Rotation):")
for col, val in zip(featureCols, pcsVectors[:, 1]):
    print(f"        {col:20s} : {val:+.4f}")

print("\n  B.3.5 PC1 Extreme Archetype Batters:")
print(f"        Minimum (Anchor Accumulator) : {playerNames[idxMinPc1]} (Score = {pc1Scores[idxMinPc1]:.2f})")
print(f"        Maximum (Aggressive Striker)  : {playerNames[idxMaxPc1]} (Score = {pc1Scores[idxMaxPc1]:.2f})")

print("\n  B.3.6 Parity Check with Scikit Learn PCA:")
print(f"        Direction Alignment |cos(theta)| : [{alignments[0]:.6f}, {alignments[1]:.6f}, {alignments[2]:.6f}]")
print(f"        EVR Scratch vs Sklearn           : [{evr[0]:.4f}, {evr[1]:.4f}, {evr[2]:.4f}] vs [{evrSk[0]:.4f}, {evrSk[1]:.4f}, {evrSk[2]:.4f}]")
print("  B.3.7 Scouting map saved to figures/task_b3_pca_scouting_map.png")
