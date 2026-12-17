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
playerNames = task_b0.playerNames
roles = task_b0.roles
pcs3 = task_b3.pcsVectors[:, :3]
Z_pca3 = Z @ pcs3

# Sort all 140 batters alphabetically
sortIdx = np.argsort(playerNames)
sortedNames = playerNames[sortIdx]
sortedZ = Z[sortIdx]
sortedZ_pca3 = Z_pca3[sortIdx]
sortedRoles = roles[sortIdx]

# B.6.2 Cosine similarity and top_k functions manually
def cosine_similarity(u, v):
    dotProduct = np.dot(u, v)
    normU = np.linalg.norm(u)
    normV = np.linalg.norm(v)
    if normU == 0 or normV == 0:
        return 0.0
    return dotProduct / (normU * normV)


def top_k(queryVector, M, k=5, queryIndex=None):
    numRows = M.shape[0]
    similarities = []
    for i in range(numRows):
        if queryIndex is not None and i == queryIndex:
            continue
        sim = cosine_similarity(queryVector, M[i])
        similarities.append((i, sortedNames[i], sim))
    similarities.sort(key=lambda item: item[2], reverse=True)
    return similarities[:k]


# B.6.3 Query 1: position seed % 140
queryIndex = 867 % 140  # 27 -> DJ Mitchell
queryPlayer = sortedNames[queryIndex]

top5_12D = top_k(sortedZ[queryIndex], sortedZ, k=5, queryIndex=queryIndex)
top5_3D = top_k(sortedZ_pca3[queryIndex], sortedZ_pca3, k=5, queryIndex=queryIndex)

# Query 2: Custom chosen batter (Mohammad Rizwan)
customQuery = "Mohammad Rizwan"
customIndex = np.where(sortedNames == customQuery)[0][0]

top5_custom_12D = top_k(sortedZ[customIndex], sortedZ, k=5, queryIndex=customIndex)
top5_custom_3D = top_k(sortedZ_pca3[customIndex], sortedZ_pca3, k=5, queryIndex=customIndex)

# 2x2 comparison plot without hyphens
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Subplot (0, 0): Mitchell 12D
names_m12 = [item[1] for item in top5_12D]
sims_m12 = [item[2] for item in top5_12D]
axes[0, 0].bar(names_m12, sims_m12, color="#1f77b4", alpha=0.9, width=0.55)
axes[0, 0].set_title(f"Query {queryPlayer}: 12D Feature Space", fontsize=11, fontweight="bold")
axes[0, 0].set_ylabel("Cosine Similarity", fontsize=10)
axes[0, 0].set_ylim(0.5, 1.02)
axes[0, 0].grid(True, linestyle="--", alpha=0.5, axis="y")
for i, v in enumerate(sims_m12):
    axes[0, 0].text(i, v + 0.01, f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")

# Subplot (0, 1): Mitchell 3D PCA
names_m3 = [item[1] for item in top5_3D]
sims_m3 = [item[2] for item in top5_3D]
axes[0, 1].bar(names_m3, sims_m3, color="#ff7f0e", alpha=0.9, width=0.55)
axes[0, 1].set_title(f"Query {queryPlayer}: 3D PCA Space", fontsize=11, fontweight="bold")
axes[0, 1].set_ylabel("Cosine Similarity", fontsize=10)
axes[0, 1].set_ylim(0.5, 1.02)
axes[0, 1].grid(True, linestyle="--", alpha=0.5, axis="y")
for i, v in enumerate(sims_m3):
    axes[0, 1].text(i, v + 0.01, f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")

# Subplot (1, 0): Custom 12D
names_r12 = [item[1] for item in top5_custom_12D]
sims_r12 = [item[2] for item in top5_custom_12D]
axes[1, 0].bar(names_r12, sims_r12, color="#2ca02c", alpha=0.9, width=0.55)
axes[1, 0].set_title(f"Query {customQuery}: 12D Feature Space", fontsize=11, fontweight="bold")
axes[1, 0].set_ylabel("Cosine Similarity", fontsize=10)
axes[1, 0].set_ylim(0.5, 1.02)
axes[1, 0].grid(True, linestyle="--", alpha=0.5, axis="y")
for i, v in enumerate(sims_r12):
    axes[1, 0].text(i, v + 0.01, f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")

# Subplot (1, 1): Custom 3D PCA
names_r3 = [item[1] for item in top5_custom_3D]
sims_r3 = [item[2] for item in top5_custom_3D]
axes[1, 1].bar(names_r3, sims_r3, color="#d62728", alpha=0.9, width=0.55)
axes[1, 1].set_title(f"Query {customQuery}: 3D PCA Space", fontsize=11, fontweight="bold")
axes[1, 1].set_ylabel("Cosine Similarity", fontsize=10)
axes[1, 1].set_ylim(0.5, 1.02)
axes[1, 1].grid(True, linestyle="--", alpha=0.5, axis="y")
for i, v in enumerate(sims_r3):
    axes[1, 1].text(i, v + 0.01, f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")

for ax in axes.flat:
    ax.tick_params(axis="x", rotation=20)

plt.suptitle("Task B6.3: Vector Search Top 5 Matches in 12D Feature Space vs 3D PCA Space", fontsize=13, fontweight="bold", y=0.99)
plt.tight_layout()

os.makedirs("figures", exist_ok=True)
os.makedirs("partB/figures", exist_ok=True)
plt.savefig("figures/task_b6_vector_search_comparison.png", dpi=300)
plt.savefig("partB/figures/task_b6_vector_search_comparison.png", dpi=300)
if os.environ.get("SHOW_PLOTS", "1") == "1":
    try:
        plt.show()
    except Exception:
        pass
plt.close()

print("Task B.6 Cosine Vector Search and AI Semantic Retrieval")
print(f"\n  B.6.1 Alphabetical Query 1: {queryPlayer} (Index {queryIndex} = 867 mod 140, Role: {sortedRoles[queryIndex]})")
print("        Top 5 Most Similar Batters in 12D Feature Space:")
for rank, (idx, name, sim) in enumerate(top5_12D, 1):
    role = sortedRoles[idx]
    print(f"          {rank}. {name:16s} (Role: {role:6s}) : Cosine Similarity = {sim:.4f}")

print("\n        Top 5 Most Similar Batters in Compressed 3D PCA Space:")
for rank, (idx, name, sim) in enumerate(top5_3D, 1):
    role = sortedRoles[idx]
    print(f"          {rank}. {name:16s} (Role: {role:6s}) : Cosine Similarity = {sim:.4f}")

print(f"\n  B.6.2 Custom Player Query 2: {customQuery} (Index {customIndex}, Role: {sortedRoles[customIndex]})")
print("        Top 5 Most Similar Batters in 12D Feature Space:")
for rank, (idx, name, sim) in enumerate(top5_custom_12D, 1):
    role = sortedRoles[idx]
    print(f"          {rank}. {name:16s} (Role: {role:6s}) : Cosine Similarity = {sim:.4f}")

print("\n        Top 5 Most Similar Batters in Compressed 3D PCA Space:")
for rank, (idx, name, sim) in enumerate(top5_custom_3D, 1):
    role = sortedRoles[idx]
    print(f"          {rank}. {name:16s} (Role: {role:6s}) : Cosine Similarity = {sim:.4f}")

print("\n  B.6.3 Theoretical Analysis (Vector Databases, RAG and Embeddings):")
print("        An embedding maps discrete entities (players, words, songs) into dense continuous vector space where")
print("        geometric proximity mirrors domain similarity. Vector databases (e.g., Pinecone, Milvus, FAISS) index")
print("        these embeddings using HNSW graph algorithms for rapid sub millisecond nearest neighbor retrieval.")
print("        Cosine Similarity vs Euclidean Distance: Cosine similarity measures directional alignment (style/profile)")
print("        independent of vector magnitude (total volume), preventing high sample players from dominating.")
print("        Searching in 3D PCA vs 12D Full Space: Searching in 3D compresses storage, accelerates indexing by 4x,")
print("        and filters idiosyncratic noise, but loses 19.45% of fine grained variance (death overs and dot ball nuances).")
print("  B.6.4 Vector search comparison plot saved to figures/task_b6_vector_search_comparison.png")
