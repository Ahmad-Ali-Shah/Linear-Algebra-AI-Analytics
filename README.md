# Linear Algebra & AI Analytics

From-scratch **Machine Learning, Spectral Graph Partitioning, and AI Vector Search** in Python & NumPy on real T20I match data (`Variant 3`, Seed `867`).

- **Authors:** Ahmad Ali Shah (`25i-0817`) & Akibur Islam (`25i-1050`) — FAST-NUCES Islamabad
- **Full Technical Report:** [report.pdf](./report.pdf)
- **Notebooks:** [part_A.ipynb](./part_A.ipynb) · [part_B.ipynb](./part_B.ipynb)

---

## Key Results (Points)

### Part A — Score Prediction via Least Squares
- Built **3 Ordinary Least Squares solvers from scratch**: Normal Equations, QR Decomposition + Back-Substitution, and Gradient Descent.
- Verified numerical parity against `scikit-learn` and beat standard broadcast run-rate projections.
- Analyzed feature correlations, residual orthogonality, and learning-rate convergence.

### Part B — Eigenvectors, Rayleigh Quotient & AI Vector Search
- **PCA (Unsupervised):** Covariance eigendecomposition from scratch to compress 12D batter profiles into 3D.
- **Fisher's Linear Discriminant (Supervised):** Generalized Rayleigh quotient maximizing class separation across batting roles.
- **Spectral Graph Partitioning:** Fiedler-vector cut on k-NN player similarity graphs achieving **96.9% partition accuracy** (`k=10`).
- **AI Vector Search:** Cosine-similarity retrieval comparing **12D feature space vs 3D PCA embeddings** (core RAG / recommendation primitive).

---

## Visual Outputs

### 1. Unsupervised PCA vs. Supervised Fisher LDA
![PCA vs Fisher LDA](figures/task_b4_pca_vs_lda_comparison.png)

### 2. Spectral Graph Partitioning (`96.9%` Accuracy)
![Spectral Graph Partitioning](figures/task_b5_spectral_partition.png)

### 3. AI Vector Search — 12D Feature Space vs. 3D PCA Space
![Vector Search Comparison](figures/task_b6_vector_search_comparison.png)

### 4. Gradient Descent Convergence Across Learning Rates
![Gradient Descent Convergence](figures/task_a4_loss_curves.png)

---

## Run Locally

```bash
pip install -r requirements.txt
python3 partA/partAMain.py
python3 partB/partBMain.py
```
