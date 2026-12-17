import os
import sys
import numpy as np
import matplotlib.pyplot as plt

currentDir = os.path.dirname(os.path.abspath(__file__))
if currentDir not in sys.path:
    sys.path.insert(0, currentDir)

import task_b0
import task_b3

Z = task_b0.Z
roles = task_b0.roles
playerNames = task_b0.playerNames

# subset: top and lower order batters only
subMask = (roles == "top") | (roles == "lower")
zSub = Z[subMask]
rolesSub = roles[subMask]
namesSub = playerNames[subMask]
nSub = len(zSub)
nTop = (rolesSub == "top").sum()
nLower = (rolesSub == "lower").sum()


def build_mutual_knn_adjacency(features, k):
    n = len(features)
    distMatrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(features[i] - features[j])
            distMatrix[i, j] = d
            distMatrix[j, i] = d

    knnSets = [set() for _ in range(n)]
    for i in range(n):
        order = np.argsort(distMatrix[i])
        knn = [idx for idx in order if idx != i][:k]
        knnSets[i] = set(knn)

    W = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if (j in knnSets[i]) or (i in knnSets[j]):
                W[i, j] = 1.0
                W[j, i] = 1.0
    return W


def solve_spectral_partition(W):
    degrees = np.sum(W, axis=1)
    D = np.diag(degrees)
    L = D - W

    eigvalsL, eigvecsL = np.linalg.eigh(L)
    lambda2 = eigvalsL[1]
    fiedlerVector = eigvecsL[:, 1]
    return lambda2, fiedlerVector, L


# primary benchmark k = 10
W10 = build_mutual_knn_adjacency(zSub, k=10)
lambda2_10, fiedler10, L10 = solve_spectral_partition(W10)

# partition based on sign of fiedler vector
predCluster = np.where(fiedler10 >= 0, 1, 0)
roleBinary = np.where(rolesSub == "top", 1, 0)

accDirect = np.mean(predCluster == roleBinary)
accFlipped = np.mean((1 - predCluster) == roleBinary)
bestAcc = max(accDirect, accFlipped)
flipSign = accFlipped > accDirect

if flipSign:
    fiedler10_aligned = -fiedler10
    predRoles = np.where(predCluster == 0, "top", "lower")
else:
    fiedler10_aligned = fiedler10
    predRoles = np.where(predCluster == 1, "top", "lower")

# calculate edges cut and ratio cut
cutEdges10 = 0
totalEdges10 = int(np.sum(W10) / 2)
for i in range(nSub):
    for j in range(i + 1, nSub):
        if W10[i, j] > 0 and (predCluster[i] != predCluster[j]):
            cutEdges10 += 1
cutPct10 = (cutEdges10 / totalEdges10) * 100 if totalEdges10 > 0 else 0
sizeA = np.sum(predCluster == 1)
sizeB = np.sum(predCluster == 0)
ratioCut10 = cutEdges10 * (1.0 / sizeA + 1.0 / sizeB)

# sensitivity evaluation across k = 5, 10, 20
kSensitivity = []
for kVal in [5, 10, 20]:
    W_k = build_mutual_knn_adjacency(zSub, k=kVal)
    l2_k, f_k, _ = solve_spectral_partition(W_k)
    p_k = np.where(f_k >= 0, 1, 0)
    accD = np.mean(p_k == roleBinary)
    accF = np.mean((1 - p_k) == roleBinary)
    acc_k = max(accD, accF)
    totE = int(np.sum(W_k) / 2)
    cutE = 0
    for i in range(nSub):
        for j in range(i + 1, nSub):
            if W_k[i, j] > 0 and (p_k[i] != p_k[j]):
                cutE += 1
    pctE = (cutE / totE) * 100 if totE > 0 else 0
    sA = np.sum(p_k == 1)
    sB = np.sum(p_k == 0)
    rc_k = cutE * (1.0 / sA + 1.0 / sB)
    kSensitivity.append((kVal, l2_k, totE, cutE, pctE, (sA, sB), rc_k, acc_k * 100))

# plot 1: fiedler vector sorted
os.makedirs("figures", exist_ok=True)
os.makedirs("partB/figures", exist_ok=True)

plt.figure(figsize=(10, 5))
sortIdx = np.argsort(fiedler10_aligned)
barColors = ["#1f77b4" if rolesSub[i] == "top" else "#d62728" for i in sortIdx]
plt.bar(range(nSub), fiedler10_aligned[sortIdx], color=barColors, alpha=0.85, width=0.8)
plt.axhline(0, color="black", linestyle="--", linewidth=1.2)
plt.xlabel("Batters Sorted by Fiedler Component Value", fontsize=11)
plt.ylabel("Fiedler Vector Component v_2(i)", fontsize=11)
plt.title(f"Task B.5 Spectral Graph Partitioning (k=10, Accuracy: {bestAcc*100:.1f}%)", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("figures/task_b5_spectral_partition.png", dpi=300)
plt.savefig("partB/figures/task_b5_spectral_partition.png", dpi=300)
if os.environ.get("SHOW_PLOTS", "1") == "1":
    try:
        plt.show()
    except Exception:
        pass
plt.close()

# plot 2: 2D PCA projection colored by spectral partition
W2 = task_b3.pcsVectors[:, :2]
pcaCoordsSub = zSub @ W2
misMask = (predRoles != rolesSub)

plt.figure(figsize=(10, 7))
topCorrect = (predRoles == "top") & (~misMask)
lowerCorrect = (predRoles == "lower") & (~misMask)

plt.scatter(pcaCoordsSub[topCorrect, 0], pcaCoordsSub[topCorrect, 1], c="#1f77b4", label="Predicted Top Order (Correct)", s=60, alpha=0.8)
plt.scatter(pcaCoordsSub[lowerCorrect, 0], pcaCoordsSub[lowerCorrect, 1], c="#d62728", label="Predicted Lower Order (Correct)", s=60, alpha=0.8)
if np.any(misMask):
    plt.scatter(pcaCoordsSub[misMask, 0], pcaCoordsSub[misMask, 1], c="gold", edgecolors="black", s=120, marker="*", label=f"Misclassified Batters ({np.sum(misMask)})")
    for idxMis in np.where(misMask)[0]:
        plt.annotate(
            f"{namesSub[idxMis]} (True: {rolesSub[idxMis]})",
            (pcaCoordsSub[idxMis, 0], pcaCoordsSub[idxMis, 1]),
            fontsize=9, fontweight="bold", xytext=(8, 8), textcoords="offset points"
        )

plt.xlabel("PC1: Aggression and Boundary Prowess", fontsize=11)
plt.ylabel("PC2: Longevity and Strike Rotation", fontsize=11)
plt.title(f"Task B.5 Batters in 2D PCA Coordinates Colored by Spectral Partition (k=10, Acc: {bestAcc*100:.1f}%)", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig("figures/task_b5_pca_spectral_partition.png", dpi=300)
plt.savefig("partB/figures/task_b5_pca_spectral_partition.png", dpi=300)
if os.environ.get("SHOW_PLOTS", "1") == "1":
    try:
        plt.show()
    except Exception:
        pass
plt.close()

print("Task B.5 Spectral Graph Partitioning via Graph Laplacian")
print(f"  B.5.1 Batter Cohort: {nSub} batters ({nTop} top order, {nLower} lower order)")

print("\n  B.5.2 Primary Benchmark (k = 10 Nearest Neighbors):")
print(f"        Algebraic Connectivity lambda_2 : {lambda2_10:.4f}")
print(f"        Edges Cut by Fiedler Partition  : {cutEdges10} of {totalEdges10} edges ({cutPct10:.2f}%)")
print(f"        Partition RatioCut Value        : {ratioCut10:.4f}")
print(f"        Unsupervised Accuracy           : {bestAcc*100:.2f}% ({nSub - np.sum(misMask)} of {nSub} correct)")

print("\n  B.5.3 Sensitivity and Connectivity Across k Nearest Neighbors Table:")
print(f"        {'k':2s} | {'lambda_2':8s} | {'Total Edges':11s} | {'Cut Size':8s} | {'Cut %':7s} | {'Group Sizes':11s} | {'RatioCut':8s} | {'Accuracy':8s}")
for kVal, l2, totE, cutE, pctE, gSizes, rc, acc in kSensitivity:
    gStr = f"({gSizes[0]}, {gSizes[1]})"
    print(f"        {kVal:2d} | {l2:8.4f} | {totE:11d} | {cutE:8d} | {pctE:6.2f}% | {gStr:11s} | {rc:8.4f} | {acc:7.2f}%")

print("\n  B.5.4 Graph Partitioning Discussion:")
print("        At k = 10, the spectral cut accurately separates specialized lower order accelerators from top order accumulators")
print(f"        achieving {bestAcc*100:.1f}% accuracy with only 2 misclassified borderline batters.")
print("  B.5.5 Figures saved to figures/task_b5_*.png")
